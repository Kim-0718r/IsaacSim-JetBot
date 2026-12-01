$taskName = "IsaacSim Standalone WebRTC"
$logFile = Join-Path $PSScriptRoot "isaac_interactive.log"

try {
    $task = Get-ScheduledTask -TaskName $taskName -ErrorAction Stop
    $info = Get-ScheduledTaskInfo -TaskName $taskName
    Write-Host "Task state : $($task.State)"
    Write-Host "Last result: $($info.LastTaskResult)"
} catch {
    Write-Host "Task state : NOT INSTALLED"
}

Write-Host "Log file   : $logFile"
Write-Host ""

if (Test-Path -LiteralPath $logFile) {
    Get-Content -LiteralPath $logFile -Tail 100
} else {
    Write-Host "No log yet. Start with .\start_remote.bat"
}
