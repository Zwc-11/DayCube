# RUNS IN WINDOWS POWERSHELL 5.1 (the workflow step is `shell: powershell`), not pwsh 7. The script uses nothing newer than
# 5.1: no ternary, no ??, no &&, no ConvertFrom-Json -AsHashtable, no Get-Content -AsByteStream. It never touches the mouse
# and never takes a screenshot.
#
# An installed GPU pack follows the app (packs.rs, Packs::stage_updates and run_staged): the installed app compares the sha256
# of the uv.lock it ships with the one packs\<name>.state recorded when the pack was synced. It does so at its start, before
# the API and the receiver are started, and writes "installing" for a pack that differs (Windows cannot replace a DLL that a
# process has loaded, so nothing may start from a pack that is to be updated); the sync runs in the background once the window
# is up. CI (windows-latest) runs this after video-test.ps1, which has installed the "3D from video" (poses) pack
# from the same installer, so that pack is on the machine and its state records the shipped lock. Then:
#  1. the state's lock is rewritten to a wrong value (the state a pack installed from an older app's lock is in);
#  2. with -RemoveWeights (CI only: a PC's own models are not deleted without being asked) the person model's weights, which
#     are what the lock change that found this brought (rfdetr), are removed from the model cache;
#  3. the installed app is started in the self-test mode video-test.ps1 uses, on a new vault, with no capture;
#  4. the state is watched until it goes "installing" (an update: updating = true; it is there from the app's start, before the
#     API is up) and then "installed" with the shipped lock and no update_failed. Once the self-test's report gives the API's
#     port, and while the state still says "installing", the API is asked: its depth models are not started (/api/health says
#     "off": the API's DepthHolder does not start them from a pack that is installing) and /api/packs/poses says installing
#     and updating; when the update has ended the app asks the API for the pack once (Packs, lib.rs ask_api_for_pack), which has
#     the API start the depth models without a video: /api/health no longer says "off" within $warmLimitSeconds;
#  5. checked: the update's line in vault\logs\desktop.log (the old and the new lock, first 12 digits), the person model's
#     weights and licence notice back in place, the pack's log showing the fetch of the person model ready;
#  6. the app is ended as video-test.ps1 ends it (a normal close, then force), and nothing from the install or the packs
#     may be left running.
# Writes everything to $Out (pack-update-test.json has every number). Exits non-zero on any failure.
param(
  [Parameter(Mandatory = $true)][string]$Out,
  [string]$Exe = '',            # DayCube.exe, where the app is not found by itself
  [switch]$RemoveWeights        # remove the person model's weights first, so that the update has to fetch them
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$Out = (Resolve-Path -LiteralPath $Out).Path
$exeGiven = $Exe   # a script variable $exe would share the parameter's name (names are case-insensitive)

$pack = 'poses'
# The limit for the update, from the state going "installing" to "installed". On this machine the pack was synced from the
# very lock the installer ships, minutes ago (video-test.ps1), so the sync is uv's check that nothing is to do (seconds) and the
# fetch loads the three depth models and the person model (about two minutes on a runner with no GPU, and the person model's 136 MiB
# if -RemoveWeights took them away): the video test's install limit is 45 minutes, for 5 GB downloaded and unpacked. Fifteen
# minutes is several times what this takes, and a hang ends this step and not the 150-minute job.
$updateLimitMinutes = 15
# The app holds itself open for this long after its self-test report (--hold), so that it is still there when the update is
# over: the limit above, the self-test's own wait for its report (up to 8 minutes below), and five minutes for what follows.
$holdSeconds = ($updateLimitMinutes + 8 + 5) * 60
# How often the state file is looked at. The update runs a Python process that imports PyTorch (seconds), so a state that is
# there for a quarter of a second is seen.
$pollMilliseconds = 250
# The lock the state is given: the sha256 of nothing that exists (64 hexadecimal zeros), which no uv.lock has.
$wrongLock = '0' * 64
# How long after the update the API may take to have its depth models started (/api/health no longer "off"). The app asks the
# API for the pack as soon as it has seen the update end (its own look, a fifth of a second), the API answers in a few
# milliseconds and starts the models' process before it replies: a minute is far more than that and still a hang is a failure.
$warmLimitSeconds = 60
# How much of a lock the app's log line shows: SHOWN_HASH in apps/desktop/src-tauri/src/packs.rs.
$shownHash = 12
# What the update's fetch leaves, in the model cache (the person model: PEOPLE_MODEL in services/ingest/ingest/items/poses.py,
# kept in rf_home(), which is "rfdetr" beside Hugging Face's "hub" folder in HF_HOME). poses.py writes NOTICE.txt beside the
# weights only after it has checked them against their MD5 and loaded them once, so the notice is the proof that they are whole.
$weightsName = 'rf-detr-seg-medium.pt'
$noticeName = 'NOTICE.txt'
$weightsReady = 'rf-detr-seg-medium: ready'   # the line poses.py --fetch prints when it has them
$result = [ordered]@{ pack = $pack; update_limit_minutes = $updateLimitMinutes; shown_hash = $shownHash }
$app = $null
$vault = $null

# UTF-8 without a byte order mark (5.1's Set-Content -Encoding UTF8 writes one).
function Write-Text([string]$Path, [string]$Text) {
  [IO.File]::WriteAllText($Path, $Text, (New-Object Text.UTF8Encoding($false)))
}

# A file's text while the app may be writing it (its log) or renaming over it (its state): opened so that neither is blocked.
# $null where it cannot be read now.
function Read-Shared([string]$Path) {
  try {
    $stream = New-Object IO.FileStream($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, ([IO.FileShare]'ReadWrite,Delete'))
    try {
      $reader = New-Object IO.StreamReader($stream, [Text.Encoding]::UTF8)
      try { return $reader.ReadToEnd() } finally { $reader.Dispose() }
    } finally { $stream.Dispose() }
  } catch {
    return $null
  }
}

function Save-Result {
  Write-Text (Join-Path $Out 'pack-update-test.json') ($result | ConvertTo-Json -Depth 8)
}

# taskkill without /F asks the process's windows to close (WM_CLOSE); with /F it ends the tree.
function Stop-Tree([int]$ProcessId, [bool]$Force) {
  $arguments = @('/PID', "$ProcessId", '/T')
  $name = 'taskkill-close'
  if ($Force) { $arguments += '/F'; $name = 'taskkill-force' }
  Start-Process -FilePath 'taskkill.exe' -ArgumentList $arguments -Wait -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $Out "$name.txt") -RedirectStandardError (Join-Path $Out "$name.err")
}

function Show-Tail([string]$Path, [int]$Lines) {
  if (Test-Path -LiteralPath $Path) {
    Write-Host "--- last $Lines lines of $Path"
    Get-Content -LiteralPath $Path -Tail $Lines | ForEach-Object { Write-Host $_ }
  }
}

function Save-Evidence {
  if ($vault) {
    New-Item -ItemType Directory -Force -Path (Join-Path $Out 'vault-logs') | Out-Null
    Copy-Item -Recurse -Force (Join-Path $vault 'logs\*') (Join-Path $Out 'vault-logs') -ErrorAction SilentlyContinue
  }
  foreach ($name in @("$pack.log", "$pack.state")) {
    Copy-Item -Force (Join-Path $env:LOCALAPPDATA "app.daycube.desktop\packs\$name") $Out -ErrorAction SilentlyContinue
  }
}

function Fail([string]$why) {
  $result['failed'] = $why
  Save-Result
  Write-Host ('::error::' + ($why -replace '\s+', ' '))
  if ($script:app -and -not $script:app.HasExited) { Stop-Tree $script:app.Id $true; Start-Sleep -Seconds 2 }
  Save-Evidence
  if ($vault) {
    Show-Tail (Join-Path $vault 'logs\desktop.log') 30
    Show-Tail (Join-Path $vault 'logs\desktop-api.log') 30
  }
  Show-Tail (Join-Path $env:LOCALAPPDATA "app.daycube.desktop\packs\$pack.log") 30
  exit 1
}

function Get-Seconds($Clock) { [math]::Round($Clock.Elapsed.TotalSeconds, 1) }

# Processes whose program is in the install folder or in the packs folder.
function Get-Leftover {
  Get-CimInstance Win32_Process | Where-Object {
    $program = $_.ExecutablePath
    $program -and @($roots | Where-Object { $program.StartsWith($_, [StringComparison]::OrdinalIgnoreCase) }).Count -gt 0
  }
}

# packs\<pack>.state as the app wrote it: an object with state, at, lock, updating, update_failed, why (those it has), or $null.
function Read-State {
  $text = Read-Shared $stateFile
  if (-not $text) { return $null }
  try { return ($text | ConvertFrom-Json) } catch { return $null }
}

# The self-test's report if the app has written it since $launched (a report that was there before the launch is not this run's),
# else $null.
function Get-SelfTest {
  if (-not (Test-Path -LiteralPath $report)) { return $null }
  if ((Get-Item -LiteralPath $report).LastWriteTime -le $launched) { return $null }
  $text = Read-Shared $report
  if (-not $text) { return $null }
  try { return ($text | ConvertFrom-Json) } catch { return $null }
}

try {
  # The installed app: -Exe, else its uninstall entry, else the per-user folders and a search (the same order as video-test.ps1).
  $looked = @()
  $appExe = $null
  $foundBy = ''
  if ($exeGiven) {
    $looked += "-Exe $exeGiven"
    if (Test-Path -LiteralPath $exeGiven -PathType Leaf) { $appExe = Get-Item -LiteralPath $exeGiven; $foundBy = '-Exe parameter' }
  }
  if (-not $appExe) {
    foreach ($key in @('HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*',
        'HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*',
        'HKLM:\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*')) {
      $looked += "uninstall entries $key"
      foreach ($entry in @(Get-ItemProperty -Path $key -ErrorAction SilentlyContinue | Where-Object { $_.DisplayName -eq 'DayCube' })) {
        $folders = @()
        if ($entry.InstallLocation) { $folders += ([string]$entry.InstallLocation).Trim('"').Trim() }
        foreach ($command in @($entry.DisplayIcon, $entry.UninstallString)) {
          if ($command) {
            # "C:\x\uninstall.exe" /S, C:\x\DayCube.exe,0: the program's path, without quotes or arguments
            $text = ([string]$command).Trim()
            if ($text.StartsWith('"')) { $path = $text.Substring(1).Split('"')[0] }
            else { $path = ($text -replace '(?i)^(.*?\.exe).*$', '$1') }
            $folders += (Split-Path -Parent $path)
          }
        }
        foreach ($folder in $folders) {
          if ($folder -and (Test-Path -LiteralPath (Join-Path $folder 'DayCube.exe'))) {
            $appExe = Get-Item -LiteralPath (Join-Path $folder 'DayCube.exe')
            $foundBy = "uninstall entry $($entry.PSPath -replace '^.*::', '')"
            break
          }
        }
        if ($appExe) { break }
      }
      if ($appExe) { break }
    }
  }
  if (-not $appExe) {
    $candidates = @("$env:LOCALAPPDATA\DayCube\DayCube.exe", "$env:LOCALAPPDATA\Programs\DayCube\DayCube.exe")
    $looked += $candidates
    $appExe = $candidates | Where-Object { Test-Path $_ } | ForEach-Object { Get-Item $_ } | Select-Object -First 1
    if ($appExe) { $foundBy = 'per-user install folder' }
  }
  if (-not $appExe) {
    $looked += "a search of $env:LOCALAPPDATA to depth 3"
    $appExe = Get-ChildItem -Path "$env:LOCALAPPDATA" -Filter 'DayCube.exe' -Recurse -Depth 3 -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($appExe) { $foundBy = 'search of LOCALAPPDATA' }
  }
  if (-not $appExe) { Fail "DayCube.exe was not found; looked at: $($looked -join '; '). Install the app, or pass -Exe <path to DayCube.exe>" }
  $result['app_found'] = [ordered]@{ exe = $appExe.FullName; by = $foundBy }
  Write-Host "Found $($appExe.FullName) by: $foundBy"
  $installDir = $appExe.DirectoryName
  $appData = Join-Path $env:LOCALAPPDATA 'app.daycube.desktop'
  $packsDir = Join-Path $appData 'packs'
  $stateFile = Join-Path $packsDir "$pack.state"
  $packLog = Join-Path $packsDir "$pack.log"
  $python = Join-Path $packsDir "$pack\Scripts\python.exe"
  $weightsDir = Join-Path $appData 'cache\huggingface\rfdetr'
  $roots = @(($installDir.TrimEnd('\') + '\'), ($packsDir.TrimEnd('\') + '\'))

  # A running DayCube would take this start for a second launch (the single-instance plugin) and the app below would never start.
  $running = @(Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and [string]::Equals($_.ExecutablePath, $appExe.FullName, [StringComparison]::OrdinalIgnoreCase) })
  if ($running.Count -gt 0) { Fail "DayCube is running already (process $($running[0].ProcessId)): close it first, this test starts the app itself" }

  # 1. The pack and the lock the app ships. The pack must be there, as the video test left it.
  $shippedFile = Join-Path $installDir "src\services\$pack\uv.lock"
  if (-not (Test-Path -LiteralPath $shippedFile)) { Fail "the app ships no uv.lock for the $pack pack: $shippedFile" }
  $shipped = (Get-FileHash -Algorithm SHA256 -LiteralPath $shippedFile).Hash.ToLowerInvariant()
  if (-not (Test-Path -LiteralPath $python)) { Fail "the $pack pack is not installed ($python is missing): run video-test.ps1 first, which installs it" }
  $before = Read-State
  if (-not $before) { Fail "$stateFile is missing or cannot be read: the pack was not installed by this app (run video-test.ps1 first)" }
  if ($before.state -ne 'installed') { Fail "the $pack pack's state is '$($before.state)', not 'installed': the install did not end" }
  $result['shipped_lock'] = $shipped
  $result['state_before'] = [ordered]@{ lock = [string]$before.lock; at = [long]$before.at }
  # What the install recorded is the lock the app ships: the same installer, minutes ago. If it is not, the recording is what is wrong.
  if (-not $before.lock) { Fail "the state the install left has no lock: the app does not record the lock it synced to ($stateFile)" }
  if (([string]$before.lock).ToLowerInvariant() -ne $shipped) {
    Fail "the state the install left records lock $($before.lock), not the shipped $shipped"
  }
  Write-Host "The $pack pack is installed; the app ships lock $($shipped.Substring(0, $shownHash)), and the pack's state records it"

  # 2. The state of a pack installed from another lock: the same file with a wrong lock. No app is running, so nothing is racing it.
  $rewrittenAt = [long]$before.at
  Write-Text $stateFile ((([ordered]@{ state = 'installed'; at = $rewrittenAt; lock = $wrongLock }) | ConvertTo-Json -Compress))
  $check = Read-State
  if (-not $check -or ([string]$check.lock) -ne $wrongLock) { Fail "the state file was not rewritten: $(Read-Shared $stateFile)" }
  $result['wrong_lock'] = $wrongLock
  Write-Host "State rewritten with lock $($wrongLock.Substring(0, $shownHash))..."

  # The person model's weights out, so that the update has to bring them (what the lock change that found this needed).
  $result['weights_removed'] = $false
  if ($RemoveWeights) {
    if (Test-Path -LiteralPath $weightsDir) { Remove-Item -Recurse -Force -LiteralPath $weightsDir }
    if (Test-Path -LiteralPath $weightsDir) { Fail "the person model's folder could not be removed: $weightsDir" }
    $result['weights_removed'] = $true
    Write-Host "Removed $weightsDir"
  }
  Save-Result

  # 3. The app, in the self-test mode of video-test.ps1, on a new empty vault.
  $temp = if ($env:RUNNER_TEMP) { $env:RUNNER_TEMP } else { [IO.Path]::GetTempPath() }
  $vault = Join-Path $temp 'daycube-update-vault'
  if (Test-Path -LiteralPath $vault) { Remove-Item -Recurse -Force -LiteralPath $vault }
  New-Item -ItemType Directory -Force -Path $vault | Out-Null
  $report = Join-Path $Out 'selftest.json'
  # A second run into the same $Out must not take the first run's files for its own.
  foreach ($old in @('selftest.json', "$pack.log", "$pack.state", 'taskkill-close.txt', 'taskkill-close.err', 'taskkill-force.txt', 'taskkill-force.err')) {
    Remove-Item -Force -LiteralPath (Join-Path $Out $old) -ErrorAction SilentlyContinue
  }
  Remove-Item -Recurse -Force -LiteralPath (Join-Path $Out 'vault-logs') -ErrorAction SilentlyContinue
  $launched = Get-Date
  $clock = [Diagnostics.Stopwatch]::StartNew()
  $app = Start-Process -FilePath $appExe.FullName -PassThru `
    -ArgumentList '--self-test', '--vault', "`"$vault`"", '--report', "`"$report`"", '--hold', "$holdSeconds", '--no-capture'
  $logFile = Join-Path $vault 'logs\desktop.log'

  # 4. Watch the state: "installing" (an update, with the lock it began from), then "installed" with the shipped lock. The app
  # writes the self-test's report meanwhile: it must pass (the update does not hold the start up), and is read once it is there.
  $updateClock = $null
  $sawInstalling = $false
  $sawUpdating = $false
  $installingLock = $null
  $installingAt = $null
  $startedS = $null
  $selftest = $null
  $during = $null   # what the API said while the state said installing: the one look that is made, once the port is known
  $deadline = (Get-Date).AddMinutes(8)   # until the update has begun: the app's start (the video test allows the same)
  $final = $null
  while ($true) {
    if ($app.HasExited) { Fail "DayCube exited (code $($app.ExitCode)) before the update ended (state: $(Read-Shared $stateFile))" }
    $state = Read-State
    if ($state) {
      if ($state.state -eq 'installing') {
        if (-not $sawInstalling) {
          $sawInstalling = $true
          $startedS = Get-Seconds $clock
          $updateClock = [Diagnostics.Stopwatch]::StartNew()
          $deadline = (Get-Date).AddMinutes($updateLimitMinutes)
          Write-Host "The state is 'installing' $startedS s after the launch"
        }
        if ($state.updating) { $sawUpdating = $true }
        $installingLock = [string]$state.lock
        $installingAt = [long]$state.at
      } elseif ($state.state -eq 'failed') {
        Fail "the pack's state went to 'failed' (an update must leave an installed pack installed): $($state.why)"
      } elseif ($state.state -eq 'installed') {
        if ($state.update_failed) { Fail "the update failed, and the pack stays as it was (that part works): $($state.update_failed)" }
        if ($state.lock -and ([string]$state.lock).ToLowerInvariant() -eq $shipped) { $final = $state; break }
      }
    }
    if (-not $selftest) {
      $selftest = Get-SelfTest
      if ($selftest) {
        if (-not $selftest.pass) { Fail "the self-test failed: $($selftest.problems -join '; ')" }
        $result['self_test_s'] = Get-Seconds $clock
        Write-Host "The self-test passed after $($result['self_test_s']) s"
      }
    }
    # While the update runs the API must not have started the depth models, and says the pack is installing. The state is read
    # again after the question: the answer counts only if it was still "installing" (the state only goes on to "installed").
    if ($selftest -and $selftest.port -and -not $during -and $state -and $state.state -eq 'installing') {
      $asked = $null
      try {
        $apiPort = [int]$selftest.port
        $healthLook = (Invoke-WebRequest -UseBasicParsing -TimeoutSec 10 -Uri "http://127.0.0.1:$apiPort/api/health").Content | ConvertFrom-Json
        $packLook = (Invoke-WebRequest -UseBasicParsing -TimeoutSec 10 -Uri "http://127.0.0.1:$apiPort/api/packs/$pack").Content | ConvertFrom-Json
        $asked = [ordered]@{
          depth = [string]$healthLook.depth.state
          pack_installing = [bool]$packLook.installing
          pack_updating = [bool]$packLook.updating
        }
      } catch {
        $asked = $null
      }
      $again = Read-State
      if ($asked -and $again -and $again.state -eq 'installing') {
        $during = $asked
        $during['at_s'] = Get-Seconds $clock
        $result['during_update'] = $during
        Write-Host "While the state says installing: the depth models are '$($during.depth)', the pack's status says installing: $($during.pack_installing)"
        if ($during.depth -ne 'off') { Fail "the API's depth models are '$($during.depth)' while the pack is being updated: they must not start from it (expected 'off')" }
        if (-not $during.pack_installing) { Fail "GET /api/packs/$pack does not say installing while the state file does" }
        if (-not $during.pack_updating) { Fail "GET /api/packs/$pack does not say updating while the state file says updating: true" }
      }
    }
    if ((Get-Date) -gt $deadline) {
      if ($sawInstalling) { Fail "the update did not end in $updateLimitMinutes minutes (state: $(Read-Shared $stateFile))" }
      Fail "the state never went to 'installing' within 8 minutes of the launch: the app did not start an update of a pack whose recorded lock is wrong (state: $(Read-Shared $stateFile); the app's log: $(Read-Shared $logFile))"
    }
    Start-Sleep -Milliseconds $pollMilliseconds
  }
  # The only way to the shipped lock is the update, which writes "installing" before it does anything: not to have seen it
  # means it was shorter than one look (the update runs a Python process that imports PyTorch: it is not).
  if (-not $sawInstalling) { Fail "the state went to the shipped lock without being seen 'installing' (looked at every $pollMilliseconds ms): $(Read-Shared $stateFile)" }
  $updateS = Get-Seconds $updateClock
  # The look at the API during the update needs the self-test's report (the port) before the update ends; the fetch loads three
  # models, which takes minutes, so it is made. Where it was not, say so in the step's annotations and the JSON, and go on.
  if (-not $during) {
    $result['during_update'] = 'not observed'
    Write-Host '::warning::the API was not asked while the state said installing (the update ended before the self-test report gave the port), so that the depth models are not started during an update was not checked on this run'
  }
  # The self-test does not wait for the update: its report is there by now, and passes (it is read here if the loop has not).
  $until = (Get-Date).AddMinutes(8)
  while (-not $selftest -and (Get-Date) -lt $until -and -not $app.HasExited) {
    $selftest = Get-SelfTest
    if (-not $selftest) { Start-Sleep -Seconds 1 }
  }
  if (-not $selftest) { Fail 'the app wrote no self-test report' }
  if (-not $selftest.pass) { Fail "the self-test failed: $($selftest.problems -join '; ')" }
  if (-not $result.Contains('self_test_s')) { $result['self_test_s'] = Get-Seconds $clock }
  $installedAt = [long]$final.at
  $result['update'] = [ordered]@{
    started_s_after_launch = $startedS; update_s = $updateS; state_at_installing = $installingAt; state_at_installed = $installedAt
    app_count_s = $(if ($null -ne $installingAt) { $installedAt - $installingAt } else { $null })
    installing_lock = $installingLock; installed_lock = [string]$final.lock
  }
  Save-Result
  if (-not $sawUpdating) { Fail "the 'installing' state of the update does not say updating: true, which is how a quit app's leftover is told from an install ($stateFile)" }
  if ($installingLock -ne $wrongLock) { Fail "the 'installing' state did not keep the lock the pack began from ($wrongLock): '$installingLock'" }
  if ($installedAt -lt $rewrittenAt) { Fail "the installed state is older than the one this test wrote ($installedAt < $rewrittenAt)" }
  Write-Host ("The state went installing -> installed with the shipped lock in {0} s (the app's own count: {1} s)" -f $updateS, $result['update'].app_count_s)

  # 4b. The depth models the API kept back while the update ran are started by the app's look at the pack when it ended: with no
  # video dropped, /api/health leaves "off" (it says loading, ready or failed; which it is does not matter here).
  if (-not $selftest.port) { Fail 'the self-test report has no port: the API cannot be asked whether its depth models were started' }
  $warmClock = [Diagnostics.Stopwatch]::StartNew()
  $depthState = ''
  do {
    try {
      $depthState = [string]((Invoke-WebRequest -UseBasicParsing -TimeoutSec 10 -Uri "http://127.0.0.1:$([int]$selftest.port)/api/health").Content | ConvertFrom-Json).depth.state
    } catch {
      $depthState = ''
    }
    if ($depthState -and $depthState -ne 'off') { break }
    Start-Sleep -Milliseconds $pollMilliseconds
  } while ($warmClock.Elapsed.TotalSeconds -lt $warmLimitSeconds)
  $result['after_update'] = [ordered]@{ depth_state = $depthState; waited_s = Get-Seconds $warmClock }
  Save-Result
  if (-not $depthState -or $depthState -eq 'off') {
    Fail "the API's depth models were not started within $warmLimitSeconds s of the update's end (/api/health says '$depthState'): the app's look at the pack should have started them"
  }
  Write-Host "The API started its depth models when the update ended: '$depthState' after $($result['after_update'].waited_s) s, with no video dropped"

  # 5a. The app's log line, and its line for the end of the update.
  $oldShown = $wrongLock.Substring(0, $shownHash)
  $newShown = $shipped.Substring(0, $shownHash)
  $line = "pack ${pack}: lock $oldShown -> ${newShown}: updating"   # Packs::stage_updates
  $lineEnd = "pack ${pack}: updated in "
  $logText = ''
  $until = (Get-Date).AddSeconds(30)
  do {
    $logText = [string](Read-Shared $logFile)
    if ($logText.Contains($lineEnd)) { break }
    Start-Sleep -Seconds 1
  } while ((Get-Date) -lt $until)
  $result['log'] = [ordered]@{ file = $logFile; update_line = $logText.Contains($line); end_line = $logText.Contains($lineEnd) }
  Save-Result
  if (-not $logText.Contains($line)) {
    $mine = @($logText -split "`n" | Where-Object { $_ -match "pack ${pack}:" }) -join ' | '
    Fail "desktop.log has no line '$line' (its pack lines: $mine)"
  }
  if (-not $logText.Contains($lineEnd)) { Fail "desktop.log has no line '$lineEnd...' 30 s after the state said installed" }
  Write-Host "desktop.log: $line"

  # 5b. The person model: its weights and the notice poses.py writes once it has checked them, and the pack's log (which this
  # update's sync replaced) saying the fetch had them ready.
  $weights = Join-Path $weightsDir $weightsName
  $notice = Join-Path $weightsDir $noticeName
  $weightsBytes = $null
  if (Test-Path -LiteralPath $weights) { $weightsBytes = (Get-Item -LiteralPath $weights).Length }
  $packLogText = [string](Read-Shared $packLog)
  $result['person_model'] = [ordered]@{
    weights = $weights; weights_bytes = $weightsBytes; notice = (Test-Path -LiteralPath $notice); log_says_ready = $packLogText.Contains($weightsReady)
  }
  Save-Result
  if (-not $weightsBytes) { Fail "the person model's weights are not in place after the update: $weights" }
  if (-not (Test-Path -LiteralPath $notice)) { Fail "the person model's licence notice is not beside its weights (poses.py writes it once they are checked): $notice" }
  if (-not $packLogText.Contains($weightsReady)) {
    $lastLines = (@($packLogText -split "`n") | Select-Object -Last 5) -join ' | '
    Fail "$packLog does not say '$weightsReady': the update's fetch did not get the person model (the last lines: $lastLines)"
  }
  Write-Host "The person model is in place: $weightsBytes bytes, with its notice, after the update$(if ($RemoveWeights) { ' (removed before it)' } else { '' })"

  # 6. The end: a normal close first, then force. Nothing from the install or the packs may be left.
  $clock = [Diagnostics.Stopwatch]::StartNew()
  Stop-Tree $app.Id $false
  $closed = $app.WaitForExit(60000)
  $result['end'] = [ordered]@{ closed_normally = $closed; close_s = Get-Seconds $clock; forced = $false }
  if (-not $closed) {
    Write-Host 'DayCube did not exit within 60 s of a normal close: ending it'
    Stop-Tree $app.Id $true
    $result['end']['forced'] = $true
    if (-not $app.WaitForExit(30000)) { Fail 'DayCube did not exit after being ended' }
  }
  Save-Evidence
  $leftover = @(Get-Leftover)
  for ($i = 0; $leftover.Count -gt 0 -and $i -lt 15; $i++) {
    Start-Sleep -Seconds 2
    $leftover = @(Get-Leftover)
  }
  $result['end']['left_running'] = @($leftover | ForEach-Object { "$($_.ProcessId) $($_.ExecutablePath)" })
  if ($leftover.Count -gt 0) {
    $leftover | Select-Object ProcessId, ExecutablePath, CommandLine | Format-List | Out-String | Write-Host
    Fail 'processes from the install or the packs outlived the app'
  }
} catch {
  Fail "unexpected error at line $($_.InvocationInfo.ScriptLineNumber): $($_.Exception.Message)"
}

Save-Result
$duringText = 'not observed'
if ($result['during_update'] -is [System.Collections.IDictionary]) {
  $duringText = "the API's depth models were '{0}' and its pack status said installing: {1}, updating: {2}" -f $result['during_update'].depth, $result['during_update'].pack_installing, $result['during_update'].pack_updating
}
$lines = @(
  'Pack update test passed.',
  ("update: the state went installing -> installed with the shipped lock in {0} s on this runner (the app's own count {1} s), {2} s after the app was launched" -f `
      $result['update'].update_s, $result['update'].app_count_s, $result['update'].started_s_after_launch),
  ("lock: {0} -> {1}; person model {2} bytes{3}; app closed normally: {4}" -f `
      $wrongLock.Substring(0, $shownHash), $shipped.Substring(0, $shownHash), $result['person_model'].weights_bytes,
      $(if ($result['weights_removed']) { ' (removed before the update)' } else { '' }), $result['end'].closed_normally),
  "while the update ran: $duringText",
  "when it ended: the API's depth models were '$($result['after_update'].depth_state)' $($result['after_update'].waited_s) s after the state said installed, with no video dropped"
)
$lines | ForEach-Object { Write-Host $_ }
if ($env:GITHUB_STEP_SUMMARY) {
  Add-Content -LiteralPath $env:GITHUB_STEP_SUMMARY -Value (@('### An installed pack follows the app''s lock') + ($lines | ForEach-Object { "- $_" }))
}
exit 0   # the step's exit code is the last native command's, which taskkill need not have set to 0
