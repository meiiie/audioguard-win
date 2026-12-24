#Requires -Version 5.1
<#
.SYNOPSIS
    Drives Equalizer APO 1.4.x DeviceSelector.exe via official Windows UI Automation
    to automatically attach Equalizer APO to the active default physical microphone
    (Capture devices only — never touches Playback devices), lets Equalizer APO's own
    DeviceTestDialog restart AudioSrv and auto-tune SFX/EFX/MFX/LFX, and closes cleanly.

.NOTES
    Falls back safely (exit code 2, leaving DeviceSelector.exe open) if no active
    capture device exists or if checkbox toggle cannot be verified via TogglePattern.
#>
[CmdletBinding()]
param(
    [int]$WaitForInstallerPid = 0,
    [int]$DeviceSelectorPid = 0,
    [string]$ProgressFile = '',
    [string]$Lang = 'vi',
    [int]$TimeoutSeconds = 90,
    [switch]$SelfTest
)

$ErrorActionPreference = 'Stop'
$vi = ($Lang -ieq 'vi')

Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes, System.Windows.Forms

if (-not ('AgUiaNative' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;

public static class AgUiaNative {
    [StructLayout(LayoutKind.Sequential)]
    public struct POINT { public int X; public int Y; }

    [DllImport("user32.dll")]
    public static extern bool SetProcessDpiAwarenessContext(IntPtr value);
    [DllImport("user32.dll")]
    public static extern bool SetForegroundWindow(IntPtr hWnd);
    [DllImport("user32.dll")]
    public static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);
    [DllImport("user32.dll")]
    public static extern bool PostMessageW(IntPtr hWnd, uint msg, IntPtr wParam, IntPtr lParam);
    [DllImport("user32.dll")]
    public static extern bool GetCursorPos(out POINT lpPoint);
    [DllImport("user32.dll")]
    public static extern bool SetCursorPos(int X, int Y);
    [DllImport("user32.dll")]
    public static extern void mouse_event(uint dwFlags, uint dx, uint dy, uint dwData, UIntPtr dwExtraInfo);

    public static void EnablePerMonitorDpi() {
        try { SetProcessDpiAwarenessContext(new IntPtr(-4)); } catch {}
    }

    public static void ClickAtAndRestore(int x, int y) {
        POINT oldPt;
        bool had = GetCursorPos(out oldPt);
        SetCursorPos(x, y);
        System.Threading.Thread.Sleep(40);
        mouse_event(0x0002, 0, 0, 0, UIntPtr.Zero); // LEFTDOWN
        System.Threading.Thread.Sleep(35);
        mouse_event(0x0004, 0, 0, 0, UIntPtr.Zero); // LEFTUP
        System.Threading.Thread.Sleep(40);
        if (had) SetCursorPos(oldPt.X, oldPt.Y);
    }
}
'@
}

[AgUiaNative]::EnablePerMonitorDpi()

function Write-Stage([string]$Text) {
    if (-not [string]::IsNullOrWhiteSpace($ProgressFile)) {
        try {
            $enc = New-Object System.Text.UTF8Encoding($false)
            [System.IO.File]::WriteAllText($ProgressFile, $Text, $enc)
        } catch {}
    }
}

function Test-CaptureHeaderText([string]$Text) {
    if ([string]::IsNullOrWhiteSpace($Text)) { return $false }
    return ($Text -match 'Capture devices|Aufnahmeger|Périphériques de capture|捕获设备')
}

function Test-DefaultStatus([string]$Status) {
    if ([string]::IsNullOrWhiteSpace($Status)) { return $false }
    return ($Status -match 'Default device|Standardgerät|Périphérique par défaut|默认设备')
}

function Test-InactiveStatus([string]$Status) {
    if ([string]::IsNullOrWhiteSpace($Status)) { return $false }
    return ($Status -match 'Disabled|Unplugged|Deaktiviert|Nicht angeschlossen|Désactivé|Débranché|禁用|未连接')
}

function Test-InstalledStatus([string]$Status) {
    if ([string]::IsNullOrWhiteSpace($Status)) { return $false }
    return ($Status -match 'already installed|bereits installiert|déjà installé|已安装')
}

function Test-VirtualOrLoopback([string]$Conn, [string]$Dev) {
    $both = "$Conn $Dev"
    return ($both -match 'Stereo Mix|Steam Streaming|VB-Audio|CABLE Output|What U Hear|Wave Out Mix')
}

function Select-BestCaptureRow([object[]]$CaptureRows) {
    if (-not $CaptureRows -or $CaptureRows.Count -eq 0) { return $null }
    # If any active capture microphone is already hooked, nothing to change.
    foreach ($r in $CaptureRows) {
        if ($r.Checked -and (-not (Test-InactiveStatus $r.Status))) {
            return [pscustomobject]@{ Action = 'AlreadyHooked'; Row = $r }
        }
    }
    # Priority 1: Active Windows Default capture device.
    foreach ($r in $CaptureRows) {
        if ((Test-DefaultStatus $r.Status) -and (-not (Test-InactiveStatus $r.Status))) {
            return [pscustomobject]@{ Action = 'Check'; Row = $r }
        }
    }
    # Priority 2: First active physical microphone (excluding Stereo Mix / Steam Streaming).
    foreach ($r in $CaptureRows) {
        if ((-not (Test-InactiveStatus $r.Status)) -and (-not (Test-VirtualOrLoopback $r.Connector $r.Device))) {
            return [pscustomobject]@{ Action = 'Check'; Row = $r }
        }
    }
    return $null
}

if ($SelfTest) {
    $sample = @(
        [pscustomobject]@{ Connector = 'Internal AUX Jack'; Device = 'Steam Streaming Speakers'; Status = 'APO can be installed, Disabled'; Checked = $false },
        [pscustomobject]@{ Connector = 'Microphone Array'; Device = 'Realtek(R) Audio'; Status = 'APO can be installed, Default device'; Checked = $false },
        [pscustomobject]@{ Connector = 'Stereo Mix'; Device = 'Realtek(R) Audio'; Status = 'APO can be installed, Disabled'; Checked = $false },
        [pscustomobject]@{ Connector = 'Microphone'; Device = 'Realtek(R) Audio'; Status = 'APO can be installed, Unplugged'; Checked = $false },
        [pscustomobject]@{ Connector = 'Microphone'; Device = 'Steam Streaming Microphone'; Status = 'APO can be installed'; Checked = $false }
    )
    $pick = Select-BestCaptureRow $sample
    if ($null -eq $pick -or $pick.Action -ne 'Check' -or $pick.Row.Connector -ne 'Microphone Array') {
        throw "SelfTest failed: expected Microphone Array, got $($pick | ConvertTo-Json -Compress)"
    }
    $sampleDe = @(
        [pscustomobject]@{ Connector = 'Mikrofon'; Device = 'USB Audio'; Status = 'APO kann installiert werden, Standardgerät'; Checked = $false }
    )
    $pickDe = Select-BestCaptureRow $sampleDe
    if ($null -eq $pickDe -or $pickDe.Action -ne 'Check') { throw "SelfTest DE failed" }

    $sampleDone = @(
        [pscustomobject]@{ Connector = 'Microphone Array'; Device = 'Realtek(R) Audio'; Status = 'APO is already installed, Default device'; Checked = $true }
    )
    $pickDone = Select-BestCaptureRow $sampleDone
    if ($null -eq $pickDone -or $pickDone.Action -ne 'AlreadyHooked') { throw "SelfTest AlreadyHooked failed" }

    Write-Host "[OK] auto_eqapo_mic.ps1 SelfTest passed (UIA + P/Invoke + Capture selection)."
    exit 0
}

function Get-ElementToggleState($El) {
    $obj = $null
    if ($El.TryGetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern, [ref]$obj)) {
        return $obj.Current.ToggleState.ToString()
    }
    return $null
}

function Invoke-ButtonElement($Btn) {
    $inv = $null
    if ($Btn.TryGetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern, [ref]$inv)) {
        $inv.Invoke()
        return $true
    }
    return $false
}

function Find-DialogButton($WinEl, [string[]]$Names) {
    $cond = New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
        [System.Windows.Automation.ControlType]::Button
    )
    $btns = $WinEl.FindAll([System.Windows.Automation.TreeScope]::Descendants, $cond)
    for ($i = 0; $i -lt $btns.Count; $i++) {
        $b = $btns.Item($i)
        $nm = ($b.Current.Name -replace '&', '').Trim()
        foreach ($want in $Names) {
            if ($nm -ieq $want) { return $b }
        }
    }
    return $null
}

function Find-DeviceSelectorProcess([int]$DeadlineMs) {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    while ($sw.ElapsedMilliseconds -lt $DeadlineMs) {
        if ($DeviceSelectorPid -gt 0) {
            $p = Get-Process -Id $DeviceSelectorPid -ErrorAction SilentlyContinue
            if ($null -eq $p) { return $null }
            if ($p.MainWindowHandle -ne [IntPtr]::Zero) { return $p }
        } else {
            $procs = Get-Process -Name 'DeviceSelector' -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowHandle -ne [IntPtr]::Zero }
            if ($procs) { return ($procs | Select-Object -First 1) }
            if ($WaitForInstallerPid -gt 0) {
                $inst = Get-Process -Id $WaitForInstallerPid -ErrorAction SilentlyContinue
                if ($null -eq $inst) { return $null }
            }
        }
        Start-Sleep -Milliseconds 150
    }
    return $null
}

function Read-CaptureRows($WinEl) {
    $treeCond = New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
        [System.Windows.Automation.ControlType]::Tree
    )
    $tree = $WinEl.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $treeCond)
    if ($null -eq $tree) { return @() }

    $itemCond = New-Object System.Windows.Automation.OrCondition(
        (New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ControlTypeProperty, [System.Windows.Automation.ControlType]::TreeItem)),
        (New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ControlTypeProperty, [System.Windows.Automation.ControlType]::DataItem))
    )
    $items = $tree.FindAll([System.Windows.Automation.TreeScope]::Descendants, $itemCond)
    $rowsMap = @{}
    for ($i = 0; $i -lt $items.Count; $i++) {
        $el = $items.Item($i)
        $gp = $null
        if (-not $el.TryGetCurrentPattern([System.Windows.Automation.GridItemPattern]::Pattern, [ref]$gp)) { continue }
        $r = [int]$gp.Current.Row
        $c = [int]$gp.Current.Column
        if (-not $rowsMap.ContainsKey($r)) {
            $rowsMap[$r] = @{ Row = $r; Col0 = $null; Col1 = ''; Col2 = ''; Toggle = $null; HasExpand = $false }
        }
        if ($c -eq 0) {
            $rowsMap[$r].Col0 = $el
            $rowsMap[$r].Toggle = Get-ElementToggleState $el
            $exp = $null
            if ($el.TryGetCurrentPattern([System.Windows.Automation.ExpandCollapsePattern]::Pattern, [ref]$exp)) {
                $rowsMap[$r].HasExpand = $true
            }
        } elseif ($c -eq 1) {
            $rowsMap[$r].Col1 = $el.Current.Name
        } elseif ($c -eq 2) {
            $rowsMap[$r].Col2 = $el.Current.Name
        }
    }

    $ordered = $rowsMap.Values | Sort-Object { $_.Row }
    $capHeaderRow = -1
    $headerRows = @()
    foreach ($entry in $ordered) {
        if ($null -eq $entry.Col0) { continue }
        $nm0 = $entry.Col0.Current.Name
        if ($entry.HasExpand -or ($null -eq $entry.Toggle -and [string]::IsNullOrWhiteSpace($entry.Col1))) {
            $headerRows += $entry.Row
            if (Test-CaptureHeaderText $nm0) {
                $capHeaderRow = $entry.Row
            }
        }
    }
    if ($capHeaderRow -lt 0 -and $headerRows.Count -ge 2) {
        $capHeaderRow = $headerRows[1]
    }
    if ($capHeaderRow -lt 0) { return @() }

    $out = @()
    foreach ($entry in $ordered) {
        if ($entry.Row -le $capHeaderRow) { continue }
        if ($null -eq $entry.Col0 -or $null -eq $entry.Toggle) { continue }
        $out += [pscustomobject]@{
            RowIndex  = $entry.Row
            Element   = $entry.Col0
            Connector = $entry.Col0.Current.Name
            Device    = $entry.Col1
            Status    = $entry.Col2
            Checked   = ($entry.Toggle -eq 'On')
        }
    }
    return $out
}

function Enable-CaptureRowCheckbox([IntPtr]$MainHwnd, $Col0El) {
    if ((Get-ElementToggleState $Col0El) -eq 'On') { return $true }

    # Attempt 0: Official UIA TogglePattern (Qt6 QAccessibleTableCell::toggle -> Qt::Checked directly,
    # zero focus/DPI/indentation sensitivity).
    try {
        $tp = $null
        if ($Col0El.TryGetCurrentPattern([System.Windows.Automation.TogglePattern]::Pattern, [ref]$tp)) {
            $tp.Toggle()
            Start-Sleep -Milliseconds 240
            if ((Get-ElementToggleState $Col0El) -eq 'On') { return $true }
        }
    } catch {}

    # Attempt 1: Focus row via UIA Select + click row label + VK_SPACE
    [void][AgUiaNative]::ShowWindow($MainHwnd, 9) # SW_RESTORE
    [void][AgUiaNative]::SetForegroundWindow($MainHwnd)
    Start-Sleep -Milliseconds 120
    try {
        $sel = $null
        if ($Col0El.TryGetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern, [ref]$sel)) {
            $sel.Select()
        }
    } catch {}
    try { $Col0El.SetFocus() } catch {}
    Start-Sleep -Milliseconds 120
    $rect = $Col0El.Current.BoundingRectangle
    if (-not $rect.IsEmpty -and $rect.Width -gt 24 -and $rect.Height -gt 6) {
        $cy = [int][Math]::Round($rect.Top + $rect.Height * 0.5)
        $labelX = [int][Math]::Round($rect.Left + $rect.Width * 0.72)
        [AgUiaNative]::ClickAtAndRestore($labelX, $cy)
        Start-Sleep -Milliseconds 120
    }
    [System.Windows.Forms.SendKeys]::SendWait(' ')
    Start-Sleep -Milliseconds 260
    if ((Get-ElementToggleState $Col0El) -eq 'On') { return $true }

    # Attempt 2: Direct DPI-aware click across indented Qt6 QTreeView checkbox offsets
    if (-not $rect.IsEmpty -and $rect.Width -gt 8 -and $rect.Height -gt 6) {
        $cy = [int][Math]::Round($rect.Top + $rect.Height * 0.5)
        foreach ($frac in @(1.45, 1.85, 1.10, 0.55, 2.25)) {
            $cx = [int][Math]::Round($rect.Left + $rect.Height * $frac)
            if ($cx -ge $rect.Right - 4) { continue }
            [void][AgUiaNative]::SetForegroundWindow($MainHwnd)
            Start-Sleep -Milliseconds 60
            [AgUiaNative]::ClickAtAndRestore($cx, $cy)
            Start-Sleep -Milliseconds 260
            if ((Get-ElementToggleState $Col0El) -eq 'On') { return $true }
        }
    }
    return $false
}

function Get-ProcessDialogs([int]$DsPid, $MainWin) {
    $root = [System.Windows.Automation.AutomationElement]::RootElement
    $pidCond = New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::ProcessIdProperty,
        $DsPid
    )
    $winCond = New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
        [System.Windows.Automation.ControlType]::Window
    )
    $list = @()
    $seen = @{}
    foreach ($parent in @($root, $MainWin)) {
        if ($null -eq $parent) { continue }
        $cond = if ($parent -eq $root) { $pidCond } else { $winCond }
        try {
            $found = $parent.FindAll([System.Windows.Automation.TreeScope]::Children, $cond)
            for ($i = 0; $i -lt $found.Count; $i++) {
                $w = $found.Item($i)
                $h = [int64]$w.Current.NativeWindowHandle
                if ($h -ne 0 -and (-not $seen.ContainsKey($h))) {
                    $seen[$h] = $true
                    $list += $w
                }
            }
        } catch {}
    }
    return $list
}

function Watch-AndDismissFollowupDialogs([int]$DsPid, [IntPtr]$MainHwnd, $MainWin, [int]$MaxSec) {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $sawTestDialog = $false
    while ($sw.Elapsed.TotalSeconds -lt $MaxSec) {
        $proc = Get-Process -Id $DsPid -ErrorAction SilentlyContinue
        if ($null -eq $proc) { return 0 }

        $wins = @(Get-ProcessDialogs $DsPid $MainWin)
        foreach ($w in $wins) {
            $wh = [IntPtr]$w.Current.NativeWindowHandle
            if ($wh -eq $MainHwnd) { continue }

            $title = $w.Current.Name
            if ($title -match 'Testing APO|Teste APO|Test de|正在测试') {
                if (-not $sawTestDialog) {
                    $sawTestDialog = $true
                    Write-Stage $(if ($vi) {
                        'Equalizer APO đang khởi động lại Audio Service & kiểm thử micro...'
                    } else {
                        'Equalizer APO is restarting Audio Service & verifying your mic...'
                    })
                }
            }

            # Never force-reboot the PC if DeviceSelector asks "Reboot now?" -> click No.
            $yesBtn = Find-DialogButton $w @('Yes', 'Ja', 'Oui', '是')
            $noBtn = Find-DialogButton $w @('No', 'Nein', 'Non', '否')
            if ($null -ne $yesBtn -and $null -ne $noBtn -and $noBtn.Current.IsEnabled) {
                [void](Invoke-ButtonElement $noBtn)
                Start-Sleep -Milliseconds 350
                continue
            }

            # Click OK once DeviceTestDialog finishes (IsEnabled turns true) or on Info box.
            $okBtn = Find-DialogButton $w @('OK', '确定')
            if ($null -ne $okBtn -and $okBtn.Current.IsEnabled) {
                [void](Invoke-ButtonElement $okBtn)
                Start-Sleep -Milliseconds 350
            }
        }
        Start-Sleep -Milliseconds 300
    }
    return 0
}

# --- Main flow ---
Write-Stage $(if ($vi) {
    'Đang cài Equalizer APO 1.4.2 & chờ mở Device Selector...'
} else {
    'Installing Equalizer APO 1.4.2 & waiting for Device Selector...'
})

$dsProc = Find-DeviceSelectorProcess 30000
if ($null -eq $dsProc) {
    exit 0
}

Start-Sleep -Milliseconds 450
$dsHwnd = $dsProc.MainWindowHandle
$dsWin = [System.Windows.Automation.AutomationElement]::FromHandle($dsHwnd)
if ($null -eq $dsWin) {
    exit 2
}

# Wait briefly for QTreeWidget to populate devices (dismiss any startup Info modal)
$capRows = @()
for ($try = 0; $try -lt 15; $try++) {
    foreach ($dlg in @(Get-ProcessDialogs $dsProc.Id $dsWin)) {
        if ([IntPtr]$dlg.Current.NativeWindowHandle -ne $dsHwnd) {
            $infoOk = Find-DialogButton $dlg @('OK', '确定')
            if ($null -ne $infoOk -and $infoOk.Current.IsEnabled) {
                [void](Invoke-ButtonElement $infoOk)
                Start-Sleep -Milliseconds 200
            }
        }
    }
    $capRows = @(Read-CaptureRows $dsWin)
    if ($capRows.Count -gt 0) { break }
    Start-Sleep -Milliseconds 200
}

$decision = Select-BestCaptureRow $capRows
if ($null -eq $decision) {
    Write-Stage $(if ($vi) {
        'Không thấy micro đang bật — hãy tự tích micro ở mục Capture devices rồi nhấn OK.'
    } else {
        'No active mic found — please tick your mic under Capture devices and click OK.'
    })
    exit 2
}

if ($decision.Action -eq 'AlreadyHooked') {
    Write-Stage $(if ($vi) {
        'Micro mặc định đã gắn sẵn Equalizer APO — đang tiếp tục nối bộ lọc...'
    } else {
        'Default mic already hooked in Equalizer APO — connecting filter...'
    })
    $cancelBtn = Find-DialogButton $dsWin @('Close', 'Cancel', 'Schließen', 'Abbrechen', 'Fermer', 'Annuler', '关闭', '取消')
    if ($null -ne $cancelBtn -and $cancelBtn.Current.IsEnabled) {
        [void](Invoke-ButtonElement $cancelBtn)
        [void](Watch-AndDismissFollowupDialogs $dsProc.Id $dsHwnd $dsWin 15)
    }
    exit 0
}

$target = $decision.Row
Write-Stage $(if ($vi) {
    "Đang tự động chọn micro mặc định ($($target.Connector))..."
} else {
    "Auto-selecting default microphone ($($target.Connector))..."
})

$checkedOk = Enable-CaptureRowCheckbox $dsHwnd $target.Element
if (-not $checkedOk) {
    Write-Stage $(if ($vi) {
        'Hãy tích micro của bạn ở mục Capture devices rồi nhấn OK để tiếp tục.'
    } else {
        'Please tick your mic under Capture devices and click OK to continue.'
    })
    exit 2
}

# Verify OK button is now enabled before invoking (deterministic safety gate)
$okBtn = $null
for ($try = 0; $try -lt 10; $try++) {
    $okBtn = Find-DialogButton $dsWin @('OK', '确定')
    if ($null -ne $okBtn -and $okBtn.Current.IsEnabled) { break }
    Start-Sleep -Milliseconds 150
}
if ($null -eq $okBtn -or (-not $okBtn.Current.IsEnabled)) {
    exit 2
}

Write-Stage $(if ($vi) {
    'Equalizer APO đang gắn micro & khởi động lại Audio Service...'
} else {
    'Equalizer APO is attaching your mic & restarting Audio Service...'
})
[void](Invoke-ButtonElement $okBtn)

$rc = Watch-AndDismissFollowupDialogs $dsProc.Id $dsHwnd $dsWin $TimeoutSeconds
exit $rc
