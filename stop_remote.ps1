$ErrorActionPreference = "Stop"

$taskName = "IsaacSim Standalone WebRTC"
$projectDir = [System.IO.Path]::GetFullPath($PSScriptRoot).TrimEnd("\") + "\"

# Ending a scheduled task does not always terminate kit.exe because it is a
# grandchild of cmd.exe.  End the task first, then stop only Kit processes whose
# command line points into this exact project folder.
& schtasks.exe /End /TN $taskName *> $null
Start-Sleep -Seconds 2

$targets = Get-CimInstance Win32_Process -Filter "Name='kit.exe'" | Where-Object {
    $_.CommandLine -and
    $_.CommandLine.IndexOf($projectDir, [System.StringComparison]::OrdinalIgnoreCase) -ge 0
}

foreach ($target in $targets) {
    Write-Host "Stopping Isaac Sim PID $($target.ProcessId)..."
    Stop-Process -Id $target.ProcessId -Force -ErrorAction Stop
}

Start-Sleep -Seconds 2
$remaining = Get-CimInstance Win32_Process -Filter "Name='kit.exe'" | Where-Object {
    $_.CommandLine -and
    $_.CommandLine.IndexOf($projectDir, [System.StringComparison]::OrdinalIgnoreCase) -ge 0
}

if ($remaining) {
    throw "Isaac Sim is still running for this project: PID $($remaining.ProcessId -join ', ')"
}

if ($targets) {
    Write-Host "Isaac Sim stopped. You can now run start_remote.bat again."
} else {
    Write-Host "No Isaac Sim process was running for this project."
}
