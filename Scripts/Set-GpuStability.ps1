<#
.SYNOPSIS
    Show or change the Windows GPU scheduling and TDR settings that are relevant
    when diagnosing device loss (DXGI_ERROR_DEVICE_HUNG / DXGI_ERROR_DEVICE_REMOVED).

.DESCRIPTION
    Both settings live under
        HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers
    and are read by the OS/driver at boot, so a reboot is required.

      HwSchMode  1 = HAGS disabled, 2 = HAGS enabled
                 Hardware-accelerated GPU scheduling. Mixed D3D12 <-> CUDA
                 external-memory interop (as used by TensorConverter) is a known
                 source of device removal while HAGS is on. Disabling it is a
                 cheap way to rule HAGS out for an interop-related failure.

      TdrDelay   seconds the GPU may stay unresponsive before the OS resets it
                 (Windows default 2 s when the value is absent).
                 Raising it distinguishes "slow dispatch" from a real hang:
                   * completes with a large TdrDelay  -> the work is just slow
                   * still fails                       -> genuine hang/deadlock
                 It does not fix anything; it only delays detection, and a real
                 hang shows up as a freeze of up to TdrDelay seconds.

    Neither setting is a fix for running out of VRAM. A workload that oversubscribes
    the card (e.g. a torch allocator reserving more than the GPU has) can stall long
    enough to trip the TDR; raising TdrDelay only masks that.

.PARAMETER Status
    Show the current settings (default when no action switch is given).

.PARAMETER Enable
    Set HwSchMode = 2 (HAGS on).

.PARAMETER Disable
    Set HwSchMode = 1 (HAGS off).

.PARAMETER TdrDelay
    Set TdrDelay to this many seconds (1..600).

.PARAMETER ResetTdrDelay
    Delete the TdrDelay value, restoring the Windows default (2 s).

.PARAMETER Restart
    Reboot after applying changes (honours -WhatIf / -Confirm).

.EXAMPLE
    .\Set-GpuStability.ps1

.EXAMPLE
    .\Set-GpuStability.ps1 -Disable -TdrDelay 60 -Restart

.EXAMPLE
    .\Set-GpuStability.ps1 -Disable -TdrDelay 60 -WhatIf

.EXAMPLE
    .\Set-GpuStability.ps1 -ResetTdrDelay
#>
[CmdletBinding(SupportsShouldProcess)]
param(
    [switch] $Status,

    [switch] $Enable,

    [switch] $Disable,

    [ValidateRange(1, 600)]
    [int] $TdrDelay,

    [switch] $ResetTdrDelay,

    [switch] $Restart
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$keyPath = 'HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers'
$subKeyPath = 'SYSTEM\CurrentControlSet\Control\GraphicsDrivers'

if ($Enable -and $Disable) {
    throw 'Use either -Enable or -Disable, not both.'
}
if (($TdrDelay -gt 0) -and $ResetTdrDelay) {
    throw 'Use either -TdrDelay <seconds> or -ResetTdrDelay, not both.'
}

function Test-IsAdmin {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = [Security.Principal.WindowsPrincipal]::new($identity)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Assert-Admin {
    if (-not (Test-IsAdmin)) {
        throw 'This change requires an elevated (Administrator) PowerShell session. Reopen PowerShell as Administrator and run again.'
    }
}

# Uses the .NET registry API rather than Get-ItemPropertyValue: under StrictMode the
# latter throws when the value does not exist, which is the normal case for TdrDelay.
function Get-RegistryValue {
    param([Parameter(Mandatory)][string] $Name)

    $key = [Microsoft.Win32.Registry]::LocalMachine.OpenSubKey($subKeyPath)
    if ($null -eq $key) {
        return $null
    }
    try {
        return $key.GetValue($Name, $null)
    }
    finally {
        $key.Dispose()
    }
}

function Get-HagsState {
    $value = Get-RegistryValue -Name 'HwSchMode'
    switch ($value) {
        1 { [pscustomobject]@{ Raw = 1; Text = 'Disabled' } }
        2 { [pscustomobject]@{ Raw = 2; Text = 'Enabled' } }
        default { [pscustomobject]@{ Raw = $null; Text = 'Not set (Windows default for this hardware)' } }
    }
}

function Get-TdrDelayState {
    $value = Get-RegistryValue -Name 'TdrDelay'
    if ($null -eq $value) {
        [pscustomobject]@{ Raw = $null; Text = 'Not set (Windows default: 2 s)' }
    }
    else {
        [pscustomobject]@{ Raw = [int]$value; Text = ('{0} s' -f $value) }
    }
}

function Show-State {
    $hags = Get-HagsState
    $tdr = Get-TdrDelayState
    Write-Host ("HAGS     : {0}" -f $hags.Text)
    Write-Host ("TdrDelay : {0}" -f $tdr.Text)
    Write-Host ("Key      : {0}" -f $keyPath)
}

Show-State

$actionTaken = $false

if ($Enable -or $Disable) {
    $targetValue = if ($Enable) { 2 } else { 1 }
    $targetText = if ($targetValue -eq 2) { 'Enabled' } else { 'Disabled' }
    $current = Get-HagsState

    if ($current.Raw -eq $targetValue) {
        Write-Host ("HAGS is already {0}; no change needed." -f $targetText)
    }
    elseif ($PSCmdlet.ShouldProcess("$keyPath\HwSchMode", "Set to $targetValue ($targetText)")) {
        Assert-Admin
        New-Item -Path $keyPath -Force | Out-Null
        Set-ItemProperty -Path $keyPath -Name 'HwSchMode' -Value $targetValue -Type DWord
        Write-Host ("HAGS set to: {0} (HwSchMode = {1})" -f $targetText, $targetValue)
        $actionTaken = $true
    }
}

if ($TdrDelay -gt 0) {
    $current = Get-TdrDelayState
    if ($current.Raw -eq $TdrDelay) {
        Write-Host ("TdrDelay is already {0} s; no change needed." -f $TdrDelay)
    }
    elseif ($PSCmdlet.ShouldProcess("$keyPath\TdrDelay", "Set to $TdrDelay seconds")) {
        Assert-Admin
        New-Item -Path $keyPath -Force | Out-Null
        Set-ItemProperty -Path $keyPath -Name 'TdrDelay' -Value $TdrDelay -Type DWord
        Write-Host ("TdrDelay set to: {0} s" -f $TdrDelay)
        Write-Host 'Note: a large TdrDelay only delays detection of a hang; it does not fix one.'
        $actionTaken = $true
    }
}

if ($ResetTdrDelay) {
    $current = Get-TdrDelayState
    if ($null -eq $current.Raw) {
        Write-Host 'TdrDelay is not set; already using the Windows default (2 s).'
    }
    elseif ($PSCmdlet.ShouldProcess("$keyPath\TdrDelay", 'Remove value (restore Windows default)')) {
        Assert-Admin
        Remove-ItemProperty -Path $keyPath -Name 'TdrDelay'
        Write-Host 'TdrDelay removed; Windows default (2 s) will apply after reboot.'
        $actionTaken = $true
    }
}

if ($actionTaken) {
    Write-Host ''
    Show-State
    Write-Host 'A reboot is required for these settings to take effect.'

    if ($Restart) {
        if ($PSCmdlet.ShouldProcess($env:COMPUTERNAME, 'Restart computer')) {
            Restart-Computer -Force
        }
        else {
            Write-Host 'Reboot skipped. Restart manually for the change to apply.'
        }
    }
}
elseif (-not ($Enable -or $Disable -or ($TdrDelay -gt 0) -or $ResetTdrDelay)) {
    Write-Host ''
    Write-Host 'Nothing changed. Examples:'
    Write-Host '  .\Set-GpuStability.ps1 -Disable -TdrDelay 60 -Restart'
    Write-Host '  .\Set-GpuStability.ps1 -Enable'
    Write-Host '  .\Set-GpuStability.ps1 -ResetTdrDelay'
}
