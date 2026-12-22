#include "AudioGuardAPO.h"

#include <combaseapi.h>
#include <cstring>
#include <new>

namespace {

std::atomic<LONG> g_dll_objects{0};

class AudioGuardClassFactory final : public IClassFactory {
public:
    AudioGuardClassFactory() : ref_count_(1) {
        g_dll_objects.fetch_add(1, std::memory_order_relaxed);
    }

    ~AudioGuardClassFactory() {
        g_dll_objects.fetch_sub(1, std::memory_order_relaxed);
    }

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppvObject) override {
        if (!ppvObject) {
            return E_POINTER;
        }
        *ppvObject = nullptr;
        if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, IID_IClassFactory)) {
            *ppvObject = static_cast<IClassFactory*>(this);
            AddRef();
            return S_OK;
        }
        return E_NOINTERFACE;
    }

    ULONG STDMETHODCALLTYPE AddRef() override {
        return ref_count_.fetch_add(1, std::memory_order_relaxed) + 1;
    }

    ULONG STDMETHODCALLTYPE Release() override {
        const ULONG next = ref_count_.fetch_sub(1, std::memory_order_acq_rel) - 1;
        if (next == 0) {
            delete this;
        }
        return next;
    }

    HRESULT STDMETHODCALLTYPE CreateInstance(
        IUnknown* pUnkOuter,
        REFIID riid,
        void** ppvObject) override {
        if (!ppvObject) {
            return E_POINTER;
        }
        *ppvObject = nullptr;
        if (pUnkOuter != nullptr) {
            return CLASS_E_NOAGGREGATION;
        }
        auto* apo = new (std::nothrow) AudioGuardAPO();
        if (!apo) {
            return E_OUTOFMEMORY;
        }
        const HRESULT hr = apo->QueryInterface(riid, ppvObject);
        apo->Release();
        return hr;
    }

    HRESULT STDMETHODCALLTYPE LockServer(BOOL fLock) override {
        if (fLock) {
            g_dll_objects.fetch_add(1, std::memory_order_relaxed);
        } else {
            g_dll_objects.fetch_sub(1, std::memory_order_relaxed);
        }
        return S_OK;
    }

private:
    std::atomic<ULONG> ref_count_;
};

}  // namespace

AudioGuardAPO::AudioGuardAPO()
    : ref_count_(1),
      initialized_(false),
      locked_(false),
      num_inputs_(1),
      channels_(1),
      dsp_(nullptr) {
    g_dll_objects.fetch_add(1, std::memory_order_relaxed);
    std::memset(mic_mono_, 0, sizeof(mic_mono_));
    std::memset(far_mono_, 0, sizeof(far_mono_));
    std::memset(out_mono_, 0, sizeof(out_mono_));
}

AudioGuardAPO::~AudioGuardAPO() {
    if (dsp_) {
        audioguard_apo_destroy(dsp_);
        dsp_ = nullptr;
    }
    g_dll_objects.fetch_sub(1, std::memory_order_relaxed);
}

HRESULT STDMETHODCALLTYPE AudioGuardAPO::QueryInterface(REFIID riid, void** ppvObject) {
    if (!ppvObject) {
        return E_POINTER;
    }
    *ppvObject = nullptr;
    if (IsEqualIID(riid, IID_IUnknown) || IsEqualIID(riid, __uuidof(IAudioProcessingObject))) {
        *ppvObject = static_cast<IAudioProcessingObject*>(this);
    } else if (IsEqualIID(riid, __uuidof(IAudioProcessingObjectConfiguration))) {
        *ppvObject = static_cast<IAudioProcessingObjectConfiguration*>(this);
    } else if (IsEqualIID(riid, __uuidof(IAudioProcessingObjectRT))) {
        *ppvObject = static_cast<IAudioProcessingObjectRT*>(this);
    } else if (IsEqualIID(riid, __uuidof(IAudioGuardApoControl))) {
        *ppvObject = static_cast<IAudioGuardApoControl*>(this);
    } else {
        return E_NOINTERFACE;
    }
    AddRef();
    return S_OK;
}

ULONG STDMETHODCALLTYPE AudioGuardAPO::AddRef() {
    return ref_count_.fetch_add(1, std::memory_order_relaxed) + 1;
}

ULONG STDMETHODCALLTYPE AudioGuardAPO::Release() {
    const ULONG next = ref_count_.fetch_sub(1, std::memory_order_acq_rel) - 1;
    if (next == 0) {
        delete this;
    }
    return next;
}

HRESULT STDMETHODCALLTYPE AudioGuardAPO::Reset() {
    if (!initialized_) {
        return APOERR_NOT_INITIALIZED;
    }
    if (dsp_) {
        audioguard_apo_reset(dsp_);
    }
    return S_OK;
}

HRESULT STDMETHODCALLTYPE AudioGuardAPO::GetLatency(HNSTIME* pTime) {
    if (!pTime) {
        return E_POINTER;
    }
    // 0 algorithmic lookahead for HP-PBFDAF-AEC + TSE; 10 ms (100,000 * 100 ns) when coupled with DFN3-LL.
    *pTime = 0;
    return S_OK;
}

HRESULT STDMETHODCALLTYPE AudioGuardAPO::GetRegistrationProperties(APO_REG_PROPERTIES** ppRegProps) {
    if (!ppRegProps) {
        return E_POINTER;
    }
    constexpr UINT32 kNumInterfaces = 3;
    const SIZE_T bytes = sizeof(APO_REG_PROPERTIES) + (kNumInterfaces - 1) * sizeof(IID);
    auto* props = static_cast<APO_REG_PROPERTIES*>(CoTaskMemAlloc(bytes));
    if (!props) {
        *ppRegProps = nullptr;
        return E_OUTOFMEMORY;
    }
    std::memset(props, 0, bytes);
    props->clsid = CLSID_AudioGuardAPO;
    props->Flags = static_cast<APO_FLAG>(APO_FLAG_DEFAULT | APO_FLAG_INPLACE);
    wcscpy_s(props->szFriendlyName, L"AudioGuard-Win Zero-VRAM Capture APO (MFX)");
    wcscpy_s(props->szCopyrightInfo, L"AudioGuard-Win Research Prototype (MIT)");
    props->u32MajorVersion = 1;
    props->u32MinorVersion = 0;
    props->u32MinInputConnections = 1;
    props->u32MaxInputConnections = 2;  // 1: Mic, 2: Mic + Hardware Loopback Reference (AEC)
    props->u32MinOutputConnections = 1;
    props->u32MaxOutputConnections = 1;
    props->u32MaxInstances = 8;
    props->u32NumAPOInterfaces = kNumInterfaces;
    props->iidAPOInterfaceList[0] = __uuidof(IAudioProcessingObject);
    props->iidAPOInterfaceList[1] = __uuidof(IAudioProcessingObjectConfiguration);
    props->iidAPOInterfaceList[2] = __uuidof(IAudioProcessingObjectRT);
    *ppRegProps = props;
    return S_OK;
}

HRESULT STDMETHODCALLTYPE AudioGuardAPO::Initialize(UINT32 cbDataSize, BYTE* pbyData) {
    if (initialized_) {
        return APOERR_ALREADY_INITIALIZED;
    }
    if (cbDataSize > 0 && !pbyData) {
        return E_POINTER;
    }
    if (cbDataSize >= sizeof(APOInitBaseStruct)) {
        const auto* init = reinterpret_cast<const APOInitBaseStruct*>(pbyData);
        if (!IsEqualCLSID(init->clsid, CLSID_AudioGuardAPO)) {
            return APOERR_INVALID_APO_CLSID;
        }
    }
    dsp_ = audioguard_apo_create();
    if (!dsp_) {
        return E_OUTOFMEMORY;
    }
    initialized_ = true;
    return S_OK;
}

HRESULT STDMETHODCALLTYPE AudioGuardAPO::IsInputFormatSupported(
    IAudioMediaType* pOppositeFormat,
    IAudioMediaType* pRequestedInputFormat,
    IAudioMediaType** ppSupportedInputFormat) {
    (void)pOppositeFormat;
    if (!pRequestedInputFormat || !ppSupportedInputFormat) {
        return E_POINTER;
    }
    *ppSupportedInputFormat = pRequestedInputFormat;
    pRequestedInputFormat->AddRef();
    return S_OK;
}

HRESULT STDMETHODCALLTYPE AudioGuardAPO::IsOutputFormatSupported(
    IAudioMediaType* pOppositeFormat,
    IAudioMediaType* pRequestedOutputFormat,
    IAudioMediaType** ppSupportedOutputFormat) {
    (void)pOppositeFormat;
    if (!pRequestedOutputFormat || !ppSupportedOutputFormat) {
        return E_POINTER;
    }
    *ppSupportedOutputFormat = pRequestedOutputFormat;
    pRequestedOutputFormat->AddRef();
    return S_OK;
}

HRESULT STDMETHODCALLTYPE AudioGuardAPO::GetInputChannelCount(UINT32* pu32ChannelCount) {
    if (!pu32ChannelCount) {
        return E_POINTER;
    }
    *pu32ChannelCount = channels_;
    return S_OK;
}

HRESULT STDMETHODCALLTYPE AudioGuardAPO::LockForProcess(
    UINT32 u32NumInputConnections,
    APO_CONNECTION_DESCRIPTOR** ppInputConnections,
    UINT32 u32NumOutputConnections,
    APO_CONNECTION_DESCRIPTOR** ppOutputConnections) {
    if (!initialized_) {
        return APOERR_NOT_INITIALIZED;
    }
    if (locked_) {
        return APOERR_APO_LOCKED;
    }
    if (u32NumInputConnections < 1 || u32NumInputConnections > 2 || u32NumOutputConnections != 1) {
        return APOERR_NUM_CONNECTIONS_INVALID;
    }
    if (!ppInputConnections || !ppOutputConnections || !ppInputConnections[0] || !ppOutputConnections[0]) {
        return E_POINTER;
    }
    if (ppInputConnections[0]->u32Signature != APO_CONNECTION_DESCRIPTOR_SIGNATURE ||
        ppOutputConnections[0]->u32Signature != APO_CONNECTION_DESCRIPTOR_SIGNATURE) {
        return E_INVALIDARG;
    }
    num_inputs_ = u32NumInputConnections;
    channels_ = 1;
    if (ppInputConnections[0]->pFormat != nullptr) {
        UNCOMPRESSEDAUDIOFORMAT uaf{};
        if (SUCCEEDED(ppInputConnections[0]->pFormat->GetUncompressedAudioFormat(&uaf))) {
            if (uaf.fFramesPerSecond != static_cast<FLOAT32>(kSampleRate) ||
                uaf.dwBytesPerSampleContainer != 4) {
                return APOERR_FORMAT_NOT_SUPPORTED;
            }
            if (uaf.dwSamplesPerFrame >= 1 && uaf.dwSamplesPerFrame <= 8) {
                channels_ = uaf.dwSamplesPerFrame;
            }
        }
    }
    locked_ = true;
    return S_OK;
}

HRESULT STDMETHODCALLTYPE AudioGuardAPO::UnlockForProcess() {
    if (!locked_) {
        return APOERR_ALREADY_UNLOCKED;
    }
    locked_ = false;
    return S_OK;
}

void STDMETHODCALLTYPE AudioGuardAPO::APOProcess(
    UINT32 u32NumInputConnections,
    APO_CONNECTION_PROPERTY** ppInputConnections,
    UINT32 u32NumOutputConnections,
    APO_CONNECTION_PROPERTY** ppOutputConnections) {
    if (!locked_ || !dsp_ || u32NumInputConnections < 1 || u32NumOutputConnections < 1 ||
        !ppInputConnections || !ppOutputConnections || !ppInputConnections[0] || !ppOutputConnections[0]) {
        return;
    }
    const APO_CONNECTION_PROPERTY* in_mic = ppInputConnections[0];
    APO_CONNECTION_PROPERTY* out = ppOutputConnections[0];
    const UINT32 frames = in_mic->u32ValidFrameCount;
    out->u32ValidFrameCount = frames;

    if (in_mic->u32BufferFlags == BUFFER_SILENT || frames == 0) {
        out->u32BufferFlags = BUFFER_SILENT;
        return;
    }

    const auto* mic_ptr = reinterpret_cast<const float*>(in_mic->pBuffer);
    auto* out_ptr = reinterpret_cast<float*>(out->pBuffer);
    const float* far_ptr = nullptr;
    if (u32NumInputConnections >= 2 && ppInputConnections[1] != nullptr &&
        ppInputConnections[1]->u32BufferFlags == BUFFER_VALID &&
        ppInputConnections[1]->u32ValidFrameCount >= frames) {
        far_ptr = reinterpret_cast<const float*>(ppInputConnections[1]->pBuffer);
    }

    // Zero-allocation fast path processing in 480-sample (10 ms @ 48 kHz) blocks.
    const uint32_t ch = channels_;
    uint32_t offset = 0;
    while (offset + kHop <= frames) {
        if (ch == 1) {
            audioguard_apo_process_hop(
                dsp_,
                mic_ptr + offset,
                far_ptr ? (far_ptr + offset) : nullptr,
                out_ptr + offset);
        } else {
            const float inv_ch = 1.0f / static_cast<float>(ch);
            for (uint32_t i = 0; i < kHop; ++i) {
                float sum = 0.0f;
                for (uint32_t c = 0; c < ch; ++c) {
                    sum += mic_ptr[(offset + i) * ch + c];
                }
                mic_mono_[i] = sum * inv_ch;
                if (far_ptr) {
                    float fsum = 0.0f;
                    for (uint32_t c = 0; c < ch; ++c) {
                        fsum += far_ptr[(offset + i) * ch + c];
                    }
                    far_mono_[i] = fsum * inv_ch;
                }
            }
            audioguard_apo_process_hop(
                dsp_,
                mic_mono_,
                far_ptr ? far_mono_ : nullptr,
                out_mono_);
            for (uint32_t i = 0; i < kHop; ++i) {
                for (uint32_t c = 0; c < ch; ++c) {
                    out_ptr[(offset + i) * ch + c] = out_mono_[i];
                }
            }
        }
        offset += kHop;
    }

    // Pass through any non-480 tail frames cleanly without heap allocation.
    if (offset < frames) {
        const size_t rem = static_cast<size_t>(frames - offset) * ch;
        if (out_ptr != mic_ptr) {
            std::memcpy(out_ptr + static_cast<size_t>(offset) * ch,
                        mic_ptr + static_cast<size_t>(offset) * ch,
                        rem * sizeof(float));
        }
    }
    out->u32BufferFlags = BUFFER_VALID;
}

UINT32 STDMETHODCALLTYPE AudioGuardAPO::CalcInputFrames(UINT32 u32OutputFrameCount) {
    return u32OutputFrameCount;
}

UINT32 STDMETHODCALLTYPE AudioGuardAPO::CalcOutputFrames(UINT32 u32InputFrameCount) {
    return u32InputFrameCount;
}

HRESULT STDMETHODCALLTYPE AudioGuardAPO::UpdateWolaGains(const float* gains_129) {
    if (!initialized_ || !dsp_) {
        return APOERR_NOT_INITIALIZED;
    }
    if (!gains_129) {
        return E_POINTER;
    }
    return (audioguard_apo_update_wola_gains(dsp_, gains_129) == 0) ? S_OK : E_FAIL;
}

extern "C" HRESULT __stdcall DllGetClassObject(REFCLSID rclsid, REFIID riid, LPVOID* ppv) {
    if (!ppv) {
        return E_POINTER;
    }
    *ppv = nullptr;
    if (!IsEqualCLSID(rclsid, CLSID_AudioGuardAPO)) {
        return CLASS_E_CLASSNOTAVAILABLE;
    }
    auto* factory = new (std::nothrow) AudioGuardClassFactory();
    if (!factory) {
        return E_OUTOFMEMORY;
    }
    const HRESULT hr = factory->QueryInterface(riid, ppv);
    factory->Release();
    return hr;
}

extern "C" HRESULT __stdcall DllCanUnloadNow(void) {
    return (g_dll_objects.load(std::memory_order_acquire) == 0) ? S_OK : S_FALSE;
}
