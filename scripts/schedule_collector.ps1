# Installs (or with -Remove, deletes) a per-user task that runs src.collect every weekday at 09:05.
param(
    [switch]$Remove,
    [string]$Python = (Get-Command python).Source
)
$ErrorActionPreference = 'Stop'
$name = 'AetherEngine Data Collector'

if ($Remove) {
    Unregister-ScheduledTask -TaskName $name -Confirm:$false
    Write-Output "Removed '$name'."
    return
}
if ((Get-TimeZone).Id -ne 'India Standard Time') {
    throw 'This PC is not on India Standard Time, so a 09:05 trigger would miss the NSE session.'
}

$repo = Split-Path $PSScriptRoot -Parent
# pythonw runs without a console window.
$pythonw = Join-Path (Split-Path $Python -Parent) 'pythonw.exe'
if (-not (Test-Path $pythonw)) { throw "Not found: $pythonw" }

$action = New-ScheduledTaskAction -Execute $pythonw -Argument '-m src.collect' -WorkingDirectory $repo
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday -At '09:05'
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 8) `
    -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 5)
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings `
    -Description 'Records NSE 20-level depth from Dhan, 09:15-15:30 IST.' -Force | Out-Null
Write-Output "Installed '$name'. Next run: $((Get-ScheduledTaskInfo -TaskName $name).NextRunTime)"
