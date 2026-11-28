# RUNS IN WINDOWS POWERSHELL 5.1 (the workflow step is `shell: powershell`), not pwsh 7: DropFile.cs and the probe
# below are plain C# 5 that the .NET Framework's csc compiles against System.dll and System.Windows.Forms.dll. pwsh 7
# compiles with Roslyn against .NET 9's split reference set (System.Collections.Specialized, WinForms'
# Primitives assemblies are separate there), which `-ReferencedAssemblies System.Windows.Forms` does not cover.
# The script uses nothing newer than 5.1: no ternary, no ??, no &&, no -Parallel, no ConvertFrom-Json -AsHashtable.
#
# The installed app turns a video dropped on its window into a world (CI, windows-latest, after smoke-test.ps1
# has installed the app):
#  1. install the poses GPU pack with the app's own code (DayCube.exe --install-pack poses): the bundled uv, the
#     locked environment, the depth models;
#  2. start the app (--self-test: the API, the window and the injected token are checked first) on a new vault;
#  3. find out whether a real drop is possible on this runner: drop the video with OLE on a plain WinForms window;
#  4. drop the video on the app's window as Explorer does (the API's record of the window's requests must show its
#     POST /api/videos, with the token) or, where this runner cannot drop, POST it as the window's page would;
#  5. the world: the scan's moment in the vault with its mesh and frames, the inbox empty, the world listed;
#  6. the screen, with the window on the world;
#  7. close the app: nothing from the install or from the packs is left running.
# Writes everything to $Out (video-test.json has every number). Exits non-zero on any failure.
param(
  [Parameter(Mandatory = $true)][string]$Video,
  [Parameter(Mandatory = $true)][string]$Out,
  [string]$Exe = ''   # DayCube.exe, where the app is not found by itself
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # 5.1 draws Invoke-WebRequest's progress bar, which slows it down
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$Out = (Resolve-Path -LiteralPath $Out).Path
$Video = (Resolve-Path -LiteralPath $Video).Path
$exeGiven = $Exe   # names are case-insensitive: a script variable $exe would share the parameter's [string] type; the app's file is $appExe

$day = '2026-10-21'   # the video's container creation time (fixtures/video-walk/README.md), in America/Toronto
$result = [ordered]@{ video = $Video; bytes = (Get-Item -LiteralPath $Video).Length }
$app = $null          # DayCube's process, once started
$vault = $null
$port = 0
$headers = @{}

# UTF-8 without a byte order mark (5.1's Set-Content -Encoding UTF8 writes one).
function Write-Text([string]$Path, [string]$Text) {
  [IO.File]::WriteAllText($Path, $Text, (New-Object Text.UTF8Encoding($false)))
}

function Save-Result {
  Write-Text (Join-Path $Out 'video-test.json') ($result | ConvertTo-Json -Depth 8)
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
  Copy-Item -Force (Join-Path $env:LOCALAPPDATA 'app.daycube.desktop\packs\poses.log') $Out -ErrorAction SilentlyContinue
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
  exit 1
}

# The app's API, as the window calls it.
function Get-Json([string]$Path) {
  $reply = Invoke-WebRequest -UseBasicParsing -TimeoutSec 10 -Uri "http://127.0.0.1:$port$Path" -Headers $headers
  $reply.Content | ConvertFrom-Json
}

# The same, null where the API did not answer.
function Get-JsonOrNull([string]$Path) {
  try { Get-Json $Path } catch { $null }
}

function Get-FolderMb([string]$Path) {
  if (-not (Test-Path -LiteralPath $Path)) { return 0 }
  $total = (Get-ChildItem -LiteralPath $Path -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum
  [math]::Round([double]$total / 1MB, 1)
}

function Get-Seconds($Clock) { [math]::Round($Clock.Elapsed.TotalSeconds, 1) }

# A moment under the video's day whose scene has a mesh with triangles and its frames; null before that.
function Find-World {
  foreach ($file in @(Get-ChildItem -Path (Join-Path $vault "$day\moments\*\scene.json") -ErrorAction SilentlyContinue)) {
    try { $scene = Get-Content -LiteralPath $file.FullName -Raw | ConvertFrom-Json } catch { continue }
    $mesh = $scene.mesh
    if ($mesh -and $mesh.triangles -gt 0 -and $mesh.frames -and $mesh.frames.count -gt 0) {
      return [pscustomobject]@{ Moment = $file.Directory.Name; Folder = $file.DirectoryName; Scene = $scene }
    }
  }
  return $null
}

# Processes whose program is in the install folder or in the packs folder (the poses worker runs from there).
function Get-Leftover {
  Get-CimInstance Win32_Process | Where-Object {
    $program = $_.ExecutablePath
    $program -and @($roots | Where-Object { $program.StartsWith($_, [StringComparison]::OrdinalIgnoreCase) }).Count -gt 0
  }
}

# A WinForms window that takes dropped files, on a thread of its own with its message loop: the control that shows
# whether this runner can drop a file at all. WindowFinder lists a process's visible top-level windows.
$probeSource = @'
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Windows.Forms;

public sealed class DropProbe
{
    private readonly ManualResetEvent ready = new ManualResetEvent(false);
    private readonly ManualResetEvent done = new ManualResetEvent(false);
    private readonly List<string> dropped = new List<string>();
    private readonly object gate = new object();
    private Form form;
    private string failure = "";
    public IntPtr Handle;

    // "" once the window is shown, else why not.
    public string Start(int timeoutMs)
    {
        Thread thread = new Thread(Run);
        thread.SetApartmentState(ApartmentState.STA);
        thread.IsBackground = true;
        thread.Start();
        if (!ready.WaitOne(timeoutMs)) return "the window did not open within " + timeoutMs + " ms";
        return failure;
    }

    private void Run()
    {
        try
        {
            form = new Form();
            form.Text = "DayCube drop probe";
            form.StartPosition = FormStartPosition.Manual;
            form.SetBounds(40, 40, 360, 240);
            form.TopMost = true;
            form.AllowDrop = true;
            form.DragEnter += OnDrag;
            form.DragOver += OnDrag;
            form.DragDrop += OnDrop;
            form.Shown += delegate { Handle = form.Handle; ready.Set(); };
            Application.Run(form);
        }
        catch (Exception e)
        {
            failure = e.GetType().Name + ": " + e.Message;
            ready.Set();
        }
        finally
        {
            done.Set();
        }
    }

    private static void OnDrag(object sender, DragEventArgs e)
    {
        e.Effect = e.Data.GetDataPresent(DataFormats.FileDrop) ? DragDropEffects.Copy : DragDropEffects.None;
    }

    private void OnDrop(object sender, DragEventArgs e)
    {
        string[] files = e.Data.GetData(DataFormats.FileDrop) as string[];
        if (files == null) return;
        lock (gate) { dropped.AddRange(files); }
    }

    public string[] Dropped()
    {
        lock (gate) { return dropped.ToArray(); }
    }

    public bool Close(int timeoutMs)
    {
        Form open = form;
        if (open != null && open.IsHandleCreated) open.BeginInvoke(new MethodInvoker(delegate { open.Close(); }));
        return done.WaitOne(timeoutMs);
    }
}

public static class WindowFinder
{
    private delegate bool EnumWindowsProc(IntPtr window, IntPtr parameter);

    [DllImport("user32.dll")] private static extern bool EnumWindows(EnumWindowsProc callback, IntPtr parameter);
    [DllImport("user32.dll")] private static extern uint GetWindowThreadProcessId(IntPtr window, out uint processId);
    [DllImport("user32.dll")] private static extern bool IsWindowVisible(IntPtr window);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] private static extern int GetWindowTextLength(IntPtr window);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] private static extern int GetWindowText(IntPtr window, StringBuilder text, int capacity);

    // Each visible top-level window of the process, as "<handle>" TAB "<title>".
    public static string[] Visible(int processId)
    {
        List<string> found = new List<string>();
        EnumWindows(delegate (IntPtr window, IntPtr parameter)
        {
            uint owner;
            GetWindowThreadProcessId(window, out owner);
            if (owner == (uint)processId && IsWindowVisible(window))
            {
                StringBuilder title = new StringBuilder(GetWindowTextLength(window) + 1);
                GetWindowText(window, title, title.Capacity);
                found.Add(window.ToInt64() + "\t" + title);
            }
            return true;
        }, IntPtr.Zero);
        return found.ToArray();
    }
}
'@

try {
  # 0. The two C# sources, compiled before anything is downloaded.
  Add-Type -AssemblyName System.Windows.Forms, System.Drawing
  try {
    Add-Type -Path (Join-Path $PSScriptRoot 'DropFile.cs') -ReferencedAssemblies System.Windows.Forms
    Add-Type -TypeDefinition $probeSource -ReferencedAssemblies System.Windows.Forms, System.Drawing
  } catch {
    Fail "the drop helpers did not compile: $($_.Exception.Message)"
  }

  # The installed app: -Exe, else its uninstall entry (the installer's folder may be the owner's choice), else the
  # per-user folders and a search, as smoke-test.ps1 finds it. Every place looked at is kept for the failure line.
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
  $result['app_found'] = [ordered]@{ exe = $appExe.FullName; by = $foundBy; looked = $looked }
  Write-Host "Found $($appExe.FullName) by: $foundBy"
  $installDir = $appExe.DirectoryName
  $appData = Join-Path $env:LOCALAPPDATA 'app.daycube.desktop'
  $packLog = Join-Path $appData 'packs\poses.log'
  $roots = @(($installDir.TrimEnd('\') + '\'), ((Join-Path $appData 'packs').TrimEnd('\') + '\'))
  Write-Host "Installed at $installDir"

  # 1. The pack, installed by the app's own code.
  Write-Host 'Installing the poses pack: DayCube.exe --install-pack poses'
  $clock = [Diagnostics.Stopwatch]::StartNew()
  $packText = Join-Path $Out 'install-pack.txt'
  $install = Start-Process -FilePath $appExe.FullName -ArgumentList '--install-pack', 'poses' -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput $packText -RedirectStandardError (Join-Path $Out 'install-pack.err')
  $null = $install.Handle   # keeps the exit code readable once the process is gone
  if (-not $install.WaitForExit(45 * 60 * 1000)) {
    Stop-Tree $install.Id $true
    Show-Tail $packText 40
    Show-Tail $packLog 40
    Fail 'DayCube.exe --install-pack poses did not finish in 45 minutes'
  }
  $install.WaitForExit()
  $installCode = $install.ExitCode
  $installSeconds = Get-Seconds $clock
  Show-Tail $packText 40
  if ($installCode -ne 0) {
    Show-Tail $packLog 40
    Fail "DayCube.exe --install-pack poses exited with $installCode"
  }
  $result['pack'] = [ordered]@{
    install_s = $installSeconds
    exit_code = $installCode
    pack_mb   = Get-FolderMb (Join-Path $appData 'packs\poses')
    models_mb = Get-FolderMb (Join-Path $appData 'cache\huggingface')
  }
  Write-Host ("Pack installed in {0:N0} s: {1} MB of environment, {2} MB of models" -f $installSeconds, $result['pack'].pack_mb, $result['pack'].models_mb)
  Save-Result

  # 2. The app, on a new empty vault.
  $temp = if ($env:RUNNER_TEMP) { $env:RUNNER_TEMP } else { [IO.Path]::GetTempPath() }
  $vault = Join-Path $temp 'daycube-video-vault'
  if (Test-Path -LiteralPath $vault) { Remove-Item -Recurse -Force -LiteralPath $vault }
  New-Item -ItemType Directory -Force -Path $vault | Out-Null
  $report = Join-Path $Out 'selftest.json'
  $clock.Restart()
  $app = Start-Process -FilePath $appExe.FullName -PassThru `
    -ArgumentList '--self-test', '--vault', "`"$vault`"", '--report', "`"$report`"", '--hold', '1500', '--no-capture'
  $deadline = (Get-Date).AddMinutes(8)
  while (-not (Test-Path -LiteralPath $report) -and -not $app.HasExited -and (Get-Date) -lt $deadline) { Start-Sleep -Seconds 2 }
  if (-not (Test-Path -LiteralPath $report)) {
    $why = if ($app.HasExited) { "DayCube exited with $($app.ExitCode)" } else { 'no report within 8 minutes' }
    Fail "no self-test report: $why"
  }
  $selftest = $null
  for ($i = 0; $i -lt 10 -and -not $selftest; $i++) {
    try { $selftest = Get-Content -LiteralPath $report -Raw | ConvertFrom-Json } catch { Start-Sleep -Seconds 1 }
  }
  if (-not $selftest) { Fail 'the self-test report cannot be read' }
  if (-not $selftest.pass) { Fail "the self-test failed: $($selftest.problems -join '; ')" }
  if (-not $selftest.port) { Fail 'the self-test report has no port' }
  $port = [int]$selftest.port
  $token = (Get-Content -LiteralPath (Join-Path $vault '.token') -Raw).Trim()
  $headers = @{ Authorization = "Bearer $token" }
  $result['app'] = [ordered]@{ ready_s = Get-Seconds $clock; self_test_s = $selftest.seconds; port = $port; vault = $vault }
  Write-Host "App up on port $port after $($result['app'].ready_s) s"
  Save-Result

  # 3. Is a real drop possible here? The control: a plain window that takes files, dropped on with the same code.
  $probe = New-Object DropProbe
  $why = $probe.Start(20000)
  if ($why) {
    $oleOk = $false
    $oleNote = "the control window failed: $why"
    $oleResult = ''
    $received = @()
  } else {
    $oleResult = [DropFile]::Drop($probe.Handle, $Video, 20000)
    Start-Sleep -Seconds 1
    $received = @($probe.Dropped())
    $oleOk = ($received.Count -eq 1 -and [string]::Equals($received[0], $Video, [StringComparison]::OrdinalIgnoreCase))
    $oleNote = "DropFile said: $oleResult; the control received: $($received -join ', ')"
  }
  $probeClosed = $probe.Close(5000)   # a drag thread stuck in OLE can hold the control window's thread too
  if (-not $probeClosed) { Write-Host 'The control window did not close in 5 s' }
  $result['ole_ok'] = $oleOk
  # DropFile ends every result with its evidence: [SendInput ..., cursor ..., foreground ..., OLE callback counts].
  $evidence = if ($oleResult -match '(\[SendInput[^\]]*\])') { $Matches[1] } else { '' }
  $result['ole'] = [ordered]@{ drop = $oleResult; received = $received; evidence = $evidence; probe_closed = $probeClosed }
  if ($oleOk) {
    $result['os_drop'] = 'tested: the video was dropped on the window as Explorer drops it'
  } else {
    $result['os_drop'] = "not testable on this runner: $oleNote"
    Write-Host "os_drop: $($result['os_drop'])"
  }
  Save-Result

  # The depth models are kept loaded by the API: drop only once they are ready (load, then a warm-up of three shapes).
  $depthClock = [Diagnostics.Stopwatch]::StartNew()
  $depth = $null
  while ($true) {
    $health = Get-JsonOrNull '/api/health'
    $depth = if ($health) { $health.depth } else { $null }
    if ($depth -and $depth.state -eq 'ready') { break }
    if ($depth -and $depth.state -eq 'failed') { Fail "the depth models failed to load: $($depth.error)" }
    if ($app.HasExited) { Fail "DayCube exited (code $($app.ExitCode)) while the depth models loaded" }
    if ($depthClock.Elapsed.TotalMinutes -gt 10) { Fail "the depth models were not ready after 10 minutes (state: $($depth.state))" }
    Start-Sleep -Seconds 2
  }
  $result['depth'] = [ordered]@{ wait_s = Get-Seconds $depthClock; load_s = $depth.load_s; warm_s = $depth.warm_s; device = $depth.device }
  Write-Host "Depth models ready on $($depth.device): load $($depth.load_s) s, warm-up $($depth.warm_s) s"
  Save-Result

  # 4. The drop.
  if ($oleOk) {
    # 4a. The window must take it: the page's drop handler, WebView2 (not Tauri) handling file drops, and the
    # injected token, together.
    $main = $null
    $windows = @()
    for ($i = 0; $i -lt 30 -and -not $main; $i++) {
      $windows = @([WindowFinder]::Visible($app.Id))
      $main = $windows | Where-Object { ($_ -split "`t", 2)[1] -ceq 'DayCube' } | Select-Object -First 1
      if (-not $main) { Start-Sleep -Seconds 1 }
    }
    if (-not $main) { Fail "DayCube has no visible window titled DayCube (its windows: $($windows -join ' | '))" }
    $parts = $main -split "`t", 2
    $handle = [IntPtr][long]$parts[0]
    $result['window'] = [ordered]@{ title = $parts[1]; handle = [long]$parts[0]; windows = $windows }
    Write-Host "Dropping on the window '$($parts[1])' (handle $($parts[0]))"

    $clock = [Diagnostics.Stopwatch]::StartNew()
    $attempts = @()
    for ($nth = 1; $nth -le 2; $nth++) {   # a second drop only after a cancelled one: nothing reached the page
      $outcome = [DropFile]::Drop($handle, $Video, 30000)
      $attempts += $outcome
      Write-Host "Drop ${nth}: $outcome"
      if ($outcome -like 'dropped*') { break }
    }
    $post = $null
    $seen = $null
    $until = (Get-Date).AddSeconds(60)
    do {
      $seen = Get-JsonOrNull '/__selftest'
      $post = @($seen.requests) | Where-Object {
        $_.method -eq 'POST' -and $_.path -eq '/api/videos' -and $_.bearer -eq $true -and $_.status -eq 202
      } | Select-Object -First 1
      if (-not $post) { Start-Sleep -Seconds 1 }
    } while (-not $post -and (Get-Date) -lt $until)
    if ($seen) { Write-Text (Join-Path $Out 'window-requests.json') ($seen | ConvertTo-Json -Depth 5) }
    $result['drop'] = [ordered]@{ how = 'OLE drop on the window'; attempts = $attempts; post_seen_s = $null }
    if (-not $post) {
      $posts = @($seen.requests) | Where-Object { $_.method -eq 'POST' } | ForEach-Object { "$($_.method) $($_.path) bearer=$($_.bearer) status=$($_.status)" }
      Fail "the window did not take the drop (DropFile: $($attempts -join ' | '); POSTs the window made: $($posts -join '; '))"
    }
    $result['drop']['post_seen_s'] = Get-Seconds $clock
    Write-Host "The window sent the video: POST /api/videos, token, 202, after $($result['drop']['post_seen_s']) s"
  } else {
    # 4b. As the page would: the same request, with the token, and the job followed to its end.
    $name = [IO.Path]::GetFileName($Video)
    $modified = ([DateTimeOffset](Get-Item -LiteralPath $Video).LastWriteTimeUtc).ToUnixTimeMilliseconds()
    $uri = "http://127.0.0.1:$port/api/videos?name=$([uri]::EscapeDataString($name))&modified=$modified"
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $reply = Invoke-WebRequest -UseBasicParsing -Method Post -Uri $uri -InFile $Video -ContentType 'video/mp4' -Headers $headers -TimeoutSec 600
    if ($reply.StatusCode -ne 202) { Fail "POST /api/videos answered $($reply.StatusCode), not 202" }
    $jobId = ($reply.Content | ConvertFrom-Json).job_id
    if (-not $jobId) { Fail "POST /api/videos gave no job id: $($reply.Content)" }
    Write-Host "Job $jobId, after $(Get-Seconds $clock) s"
    $messages = @()
    $last = $null
    $errors = 0
    $deadline = (Get-Date).AddMinutes(20)
    while ($true) {
      $job = Get-JsonOrNull "/api/jobs/$jobId"
      if (-not $job) {
        $errors++
        if ($errors -gt 5) { Fail "GET /api/jobs/$jobId did not answer six times in a row" }
      } else {
        $errors = 0
        if ($job.message -ne $last) {
          $last = $job.message
          $messages += [pscustomobject]@{ s = Get-Seconds $clock; status = $job.status; message = $job.message }
          Write-Host ('{0,6:N0} s  {1}  {2}' -f $clock.Elapsed.TotalSeconds, $job.status, $job.message)
        }
        if ($job.status -eq 'failed') { Fail "the scan failed: $($job.message)" }
        if ($job.status -eq 'complete') { break }
      }
      if ($app.HasExited) { Fail "DayCube exited (code $($app.ExitCode)) while the scan ran" }
      if ((Get-Date) -gt $deadline) { Fail "the scan did not finish in 20 minutes (last message: $last)" }
      Start-Sleep -Seconds 2
    }
    $result['drop'] = [ordered]@{ how = 'POST /api/videos with the token'; job_id = $jobId; job_messages = $messages; job_s = Get-Seconds $clock }
  }
  Save-Result

  # 5. The world, within 20 minutes of the drop.
  $beat = Get-Date
  $world = Find-World
  while (-not $world) {
    if ($app.HasExited) { Fail "DayCube exited (code $($app.ExitCode)) before the scan's moment was in the vault" }
    if ($clock.Elapsed.TotalMinutes -gt 20) {
      $days = @(Get-ChildItem -LiteralPath $vault -Directory -ErrorAction SilentlyContinue | ForEach-Object { $_.Name }) -join ', '
      Fail "no moment under $day with a mesh and its frames after 20 minutes (days in the vault: $days)"
    }
    if (((Get-Date) - $beat).TotalSeconds -ge 30) {
      $beat = Get-Date
      Write-Host ('Waiting for the world: {0:N0} s since the drop' -f $clock.Elapsed.TotalSeconds)
    }
    Start-Sleep -Seconds 2
    $world = Find-World
  }
  $worldSeconds = Get-Seconds $clock
  $mesh = $world.Scene.mesh
  $keyframes = $null
  $meta = Join-Path $world.Folder 'capture\capture.json'
  if (Test-Path -LiteralPath $meta) { $keyframes = (Get-Content -LiteralPath $meta -Raw | ConvertFrom-Json).keyframes }
  if (-not $keyframes -and $world.Scene.splat.dataset) { $keyframes = $world.Scene.splat.dataset.frames }

  # The upload is removed when the scan ends: wait for that, then it must be empty.
  $inbox = Join-Path $vault 'inbox\videos'
  $until = (Get-Date).AddSeconds(120)
  while ((Test-Path -LiteralPath $inbox) -and @(Get-ChildItem -LiteralPath $inbox -Force -ErrorAction SilentlyContinue).Count -gt 0 -and (Get-Date) -lt $until) {
    Start-Sleep -Seconds 2
  }
  if ((Test-Path -LiteralPath $inbox) -and @(Get-ChildItem -LiteralPath $inbox -Force -ErrorAction SilentlyContinue).Count -gt 0) {
    $left = @(Get-ChildItem -LiteralPath $inbox -Recurse -Force | ForEach-Object { $_.FullName }) -join ', '
    Fail "inbox\videos still holds the upload after the scan: $left"
  }

  $worlds = Get-Json '/api/worlds'
  $worldList = if ($worlds -and $worlds.worlds) { @($worlds.worlds) } else { @($worlds) }
  Write-Text (Join-Path $Out 'worlds.json') (ConvertTo-Json -InputObject $worldList -Depth 5)
  $listed = $worldList | Where-Object { $_.kind -eq 'scan' -and $_.date -eq $day -and $_.id -eq $world.Moment } | Select-Object -First 1
  if (-not $listed) {
    $found = @($worldList | ForEach-Object { "$($_.kind) $($_.date) $($_.id)" }) -join '; '
    Fail "GET /api/worlds lists no scan for the moment $($world.Moment) on $day (it lists: $found)"
  }
  $result['world'] = [ordered]@{
    moment        = $world.Moment
    title         = $listed.title
    seconds       = $worldSeconds
    triangles     = $mesh.triangles
    fused_frames  = $mesh.fused_frames
    mesh_frames   = $mesh.frames.count
    keyframes     = $keyframes
    mesh_seconds  = $mesh.seconds
    mesh_ground   = $mesh.ground
    mesh_check    = $mesh.check
  }
  Write-Host ('The world, {0:N0} s after the drop: {1:N0} triangles, {2} fused frames, {3} frames for its colour, {4} keyframes' -f `
      $worldSeconds, $mesh.triangles, $mesh.fused_frames, $mesh.frames.count, $keyframes)
  Save-Result

  # The scan's latency, from the line the API appended to logs\scans.jsonl (the viewer's first_3d_ms, in a later line,
  # arrives after the job ended: wait a little for it where the drop went through the window).
  # The owner asked for a dropped video to show in 3D within 3 s: on a GPU that is a failure, on a cpu only recorded.
  $boundMs = 3000
  $scanLog = Join-Path $vault 'logs\scans.jsonl'
  $scanLine = $null
  $first3d = $null
  $until = (Get-Date).AddSeconds(30)
  do {
    $entries = @()
    if (Test-Path -LiteralPath $scanLog) {
      foreach ($text in @(Get-Content -LiteralPath $scanLog -ErrorAction SilentlyContinue)) {
        try { $entries += ($text | ConvertFrom-Json) } catch { continue }
      }
    }
    $at = -1
    for ($i = 0; $i -lt $entries.Count; $i++) { if ($entries[$i].timeline) { $at = $i } }
    if ($at -ge 0) {
      $scanLine = $entries[$at]
      $first3d = $scanLine.timeline.first_3d_ms
      for ($i = $at + 1; $i -lt $entries.Count; $i++) { if ($null -ne $entries[$i].first_3d_ms) { $first3d = $entries[$i].first_3d_ms } }
    }
    $needs3d = $oleOk -and $null -eq $first3d
    if ($scanLine -and -not $needs3d) { break }
    Start-Sleep -Seconds 2
  } while ((Get-Date) -lt $until)
  if (-not $scanLine) { Fail "logs\scans.jsonl has no scan line with a timeline ($scanLog)" }
  $timeline = $scanLine.timeline
  $device = if ($scanLine.device) { $scanLine.device } else { $depth.device }
  $modelCall = if ($null -ne $scanLine.model_call_s) { $scanLine.model_call_s } else { $timeline.model_call_s }
  $onGpu = [bool]$device -and $device -ne 'cpu'   # an unknown device is not bound
  $result['latency'] = [ordered]@{
    device = $device; bound_ms = $(if ($onGpu) { $boundMs } else { $null }); first_live_ms = $timeline.first_live_ms
    first_window_ms = $timeline.first_window_ms; complete_ms = $timeline.complete_ms; first_3d_ms = $first3d
    model_call_s = $modelCall; through_the_window = $oleOk; line = $scanLine
  }
  $shown = { param($v) if ($null -eq $v) { 'n/a' } else { "$v" } }
  $latencyLine = 'latency: first 3D {0} ms ({1}), first live {2} ms, first window {3} ms, world {4} s, device {5}' -f `
    (& $shown $first3d), $(if ($onGpu) { "bound $boundMs ms on a GPU" } else { 'not bound on cpu' }), (& $shown $timeline.first_live_ms),
    (& $shown $timeline.first_window_ms), $result['world'].seconds, $device
  Write-Host $latencyLine
  Save-Result
  if ($onGpu) {
    if ($oleOk) {
      if ($null -eq $first3d) { Fail "the viewer reported no first_3d_ms for the drop ($latencyLine)" }
      if ($first3d -ge $boundMs) { Fail "first 3D took $first3d ms, the bound is $boundMs ms ($latencyLine)" }
    } elseif ($null -eq $timeline.first_live_ms -or $timeline.first_live_ms -ge $boundMs) {
      Fail "first live took $($timeline.first_live_ms) ms, the bound is $boundMs ms ($latencyLine)"
    }
  }

  # 6. What the window shows: it moves to the new moment by itself.
  Start-Sleep -Seconds 15
  if ($app.HasExited) { Fail "DayCube exited (code $($app.ExitCode)) before the screen was taken" }
  $bounds = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
  $bitmap = New-Object System.Drawing.Bitmap $bounds.Width, $bounds.Height
  $graphics = [System.Drawing.Graphics]::FromImage($bitmap)
  $graphics.CopyFromScreen($bounds.Location, [System.Drawing.Point]::Empty, $bounds.Size)
  $bitmap.Save((Join-Path $Out 'world.png'), [System.Drawing.Imaging.ImageFormat]::Png)
  $graphics.Dispose()
  $bitmap.Dispose()

  # 7. The end: a normal close first, then force. Nothing from the install or the packs may be left.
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
$lines = @(
  'Video test passed.',
  ("pack: installed in {0:N0} s, {1} MB of environment, {2} MB of models" -f $result['pack'].install_s, $result['pack'].pack_mb, $result['pack'].models_mb),
  ("app: ready in {0:N0} s on port {1}" -f $result['app'].ready_s, $result['app'].port),
  "drop: $($result['os_drop'])",
  $latencyLine,
  ("world: {0:N0} s from the drop, {1:N0} triangles, {2} fused frames, {3} keyframes, closed normally: {4}" -f `
      $result['world'].seconds, $result['world'].triangles, $result['world'].fused_frames, $result['world'].keyframes, $result['end'].closed_normally)
)
$lines | ForEach-Object { Write-Host $_ }
if ($env:GITHUB_STEP_SUMMARY) {
  Add-Content -LiteralPath $env:GITHUB_STEP_SUMMARY -Value (@('### Dropped video, installed app') + ($lines | ForEach-Object { "- $_" }))
}
# A drag thread stuck inside DoDragDrop is a background thread (and so is its mouse thread, which stops by itself
# after the drag's time plus 15 s): neither keeps this process alive, and neither touches the app, which is ended by
# taskkill above. exit ends the host process whatever threads are left.
exit 0   # the step's exit code is the last native command's, which taskkill need not have set to 0
