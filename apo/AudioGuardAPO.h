#pragma once

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <unknwn.h>
#include <audioapotypes.h>
#include <audioenginebaseapo.h>

#include <atomic>
#include <cstdint>

// Unique CLSID for AudioGuard Capture Mode-Effect (MFX) Windows sAPO:
// {7E4A29C1-5F14-4C9B-8D72-A91B603F4E18}
static constexpr GUID CLSID_AudioGuardAPO = {
    0x7e4a29c1,
    0x5f14,
    0x4c9b,
    {0x8d, 0x72, 0xa9, 0x1b, 0x60, 0x3f, 0x4e, 0x18},
};

// Custom COM control interface for wait-free off-thread WOLA gain updates (Theorem 1):
// {7E4A29C1-5F14-4C9B-8D72-A91B603F4E19}
struct __declspec(uuid("7E4A29C1-5F14-4C9B-8D72-A91B603F4E19")) IAudioGuardApoControl
    : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE UpdateWolaGains(const float* gains_129) = 0;
};

struct ApoDspState;

extern "C" {
uint32_t audioguard_apo_hop_samples(void);
ApoDspState* audioguard_apo_create(void);
void audioguard_apo_reset(ApoDspState* handle);
int32_t audioguard_apo_update_wola_gains(ApoDspState* handle, const float* gains_129);
void audioguard_apo_set_tse(ApoDspState* handle, int32_t enabled, float similarity, int32_t speech_active);
int32_t audioguard_apo_process_hop(
    ApoDspState* handle,
    const float* mic_480,
    const float* far_opt_480,
    float* out_480);
void audioguard_apo_destroy(ApoDspState* handle);
}

class AudioGuardAPO final
    : public IAudioProcessingObject,
      public IAudioProcessingObjectConfiguration,
      public IAudioProcessingObjectRT,
      public IAudioGuardApoControl {
public:
    AudioGuardAPO();
    ~AudioGuardAPO();

    // IUnknown
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppvObject) override;
    ULONG STDMETHODCALLTYPE AddRef() override;
    ULONG STDMETHODCALLTYPE Release() override;

    // IAudioProcessingObject
    HRESULT STDMETHODCALLTYPE Reset() override;
    HRESULT STDMETHODCALLTYPE GetLatency(HNSTIME* pTime) override;
    HRESULT STDMETHODCALLTYPE GetRegistrationProperties(APO_REG_PROPERTIES** ppRegProps) override;
    HRESULT STDMETHODCALLTYPE Initialize(UINT32 cbDataSize, BYTE* pbyData) override;
    HRESULT STDMETHODCALLTYPE IsInputFormatSupported(
        IAudioMediaType* pOppositeFormat,
        IAudioMediaType* pRequestedInputFormat,
        IAudioMediaType** ppSupportedInputFormat) override;
    HRESULT STDMETHODCALLTYPE IsOutputFormatSupported(
        IAudioMediaType* pOppositeFormat,
        IAudioMediaType* pRequestedOutputFormat,
        IAudioMediaType** ppSupportedOutputFormat) override;
    HRESULT STDMETHODCALLTYPE GetInputChannelCount(UINT32* pu32ChannelCount) override;

    // IAudioProcessingObjectConfiguration
    HRESULT STDMETHODCALLTYPE LockForProcess(
        UINT32 u32NumInputConnections,
        APO_CONNECTION_DESCRIPTOR** ppInputConnections,
        UINT32 u32NumOutputConnections,
        APO_CONNECTION_DESCRIPTOR** ppOutputConnections) override;
    HRESULT STDMETHODCALLTYPE UnlockForProcess() override;

    // IAudioProcessingObjectRT (real-time audio thread: 0 heap allocs, 0 locks, 0 syscalls)
    void STDMETHODCALLTYPE APOProcess(
        UINT32 u32NumInputConnections,
        APO_CONNECTION_PROPERTY** ppInputConnections,
        UINT32 u32NumOutputConnections,
        APO_CONNECTION_PROPERTY** ppOutputConnections) override;
    UINT32 STDMETHODCALLTYPE CalcInputFrames(UINT32 u32OutputFrameCount) override;
    UINT32 STDMETHODCALLTYPE CalcOutputFrames(UINT32 u32InputFrameCount) override;

    // IAudioGuardApoControl (wait-free double-buffered 129-bin spectral gain push)
    HRESULT STDMETHODCALLTYPE UpdateWolaGains(const float* gains_129) override;

private:
    static constexpr uint32_t kHop = 480;
    static constexpr uint32_t kSampleRate = 48000;

    std::atomic<ULONG> ref_count_;
    bool initialized_;
    bool locked_;
    uint32_t num_inputs_;
    uint32_t channels_;
    ApoDspState* dsp_;

    // Pre-allocated real-time staging buffers (zero allocations in APOProcess).
    float mic_mono_[kHop];
    float far_mono_[kHop];
    float out_mono_[kHop];
};
