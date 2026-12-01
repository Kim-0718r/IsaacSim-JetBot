$ErrorActionPreference = "Stop"

$taskName = "IsaacSim Standalone WebRTC"
$projectDir = "C:\Users\tomo7\Desktop\kimstudy\IssacSim_Standalone"
$runner = Join-Path $projectDir "run_interactive_session.bat"
$currentUser = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name

if (-not (Test-Path -LiteralPath $runner)) {
    throw "Interactive runner not found: $runner"
}

$action = New-ScheduledTaskAction `
    -Execute "$env:SystemRoot\System32\cmd.exe" `
    -Argument "/d /c `"`"$runner`"`"" `
    -WorkingDirectory $projectDir

$principal = New-ScheduledTaskPrincipal `
    -UserId $currentUser `
    -LogonType Interactive `
    -RunLevel Limited

$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -MultipleInstances IgnoreNew

Register-ScheduledTask `
    -TaskName $taskName `
    -Action $action `
    -Principal $principal `
    -Settings $settings `
    -Description "Run Isaac Sim WebRTC in the logged-in Windows console session so NVST can create its video window." `
    -Force | Out-Null

Write-Host "Installed scheduled task: $taskName"
Write-Host "Run it from SSH with: .\start_remote.bat"
