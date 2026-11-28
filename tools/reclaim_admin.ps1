# reclaim_admin.ps1 — the C: reclaim that needs elevation. Run as Administrator.
#
# Every target here is a leftover artefact, not application data:
#   C:\AMD                            extracted AMD driver/chipset installer packages (Aug 2026);
#                                     drivers themselves are installed under Windows\System32
#   C:\$WinREAgent                    Windows update rollback staging (completed update)
#   C:\Windows\SoftwareDistribution\Download   Windows Update download cache (regenerates)
#   C:\Windows\Temp\*                 system temp (skips files in use)
#
# Reported free space before/after so the result is measured, not assumed.

$ErrorActionPreference = 'SilentlyContinue'

function Get-FreeGB { [math]::Round((Get-PSDrive C).Free / 1GB, 2) }

$before = Get-FreeGB
Write-Host "C: free before: $before GB"

if (-not ([Security.Principal.WindowsPrincipal] `
        [Security.Principal.WindowsIdentity]::GetCurrent()
    ).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Write-Host "NOT running as Administrator - nothing will be deleted." -ForegroundColor Red
    Write-Host "Right-click this file and choose 'Run with PowerShell' after opening an elevated prompt,"
    Write-Host "or: Start-Process powershell -Verb RunAs"
    exit 1
}

$targets = @(
    @{ Path = 'C:\AMD';                                                  Desc = 'AMD installer extraction' },
    @{ Path = 'C:\$WinREAgent';                                          Desc = 'update rollback staging' },
    @{ Path = 'C:\Windows\SoftwareDistribution\Download';                Desc = 'Windows Update cache' }
)

foreach ($t in $targets) {
    if (Test-Path -LiteralPath $t.Path) {
        $sz = (Get-ChildItem -LiteralPath $t.Path -Recurse -Force -File |
               Measure-Object Length -Sum).Sum
        Remove-Item -LiteralPath $t.Path -Recurse -Force
        $still = Test-Path -LiteralPath $t.Path
        $state = if ($still) { 'PARTIAL/denied' } else { 'removed' }
        Write-Host ("  {0,-34} {1,7:N2} GB  {2}" -f $t.Desc, ($sz / 1GB), $state)
    }
}

# system temp: skip anything locked
$sysTemp = 'C:\Windows\Temp'
if (Test-Path $sysTemp) {
    $freed = 0
    Get-ChildItem -LiteralPath $sysTemp -Force | ForEach-Object {
        $sz = if ($_.PSIsContainer) {
            (Get-ChildItem $_.FullName -Recurse -Force -File | Measure-Object Length -Sum).Sum
        } else { $_.Length }
        Remove-Item $_.FullName -Recurse -Force
        if (-not (Test-Path -LiteralPath $_.FullName)) { $freed += $sz }
    }
    Write-Host ("  {0,-34} {1,7:N2} GB  removed" -f 'C:\Windows\Temp', ($freed / 1GB))
}

$after = Get-FreeGB
Write-Host ""
Write-Host "C: free after : $after GB   (delta $([math]::Round($after - $before, 2)) GB)"
