#Requires -Version 7.2

<#
.SYNOPSIS
    Installs LCM-X (hermes-lcm-x) into a Hermes home by linking this checkout.

.DESCRIPTION
    PowerShell workalike of scripts/install.sh for Windows. It links this checkout into
    <hermes-home>\plugins\hermes-lcm-x and the bundled skill into
    <hermes-home>\skills\hermes-lcm-x, refuses to replace anything that is not already
    a link to this checkout, and prints the activation and migration steps. The refusals,
    the activation block and the migration block use install.sh's wording.

    Like install.sh, it then hands enablement to the Hermes CLI when one is on PATH:
    `hermes -p <profile> plugins enable hermes-lcm-x` (which updates config.yaml), and
    `hermes -p <profile> plugins install` for the optional local-embeddings companion, pinned
    to this checkout's commit. The host owns the companion's dependency-consent prompt. The
    link setup never deletes anything, and a separate older copy's enablement is left alone.

    Hermes home is resolved the way Hermes resolves it: -HermesHome / HERMES_HOME (with ~,
    $VAR, ${VAR} and %VAR% expanded), else %LOCALAPPDATA%\hermes on Windows (or ~/.hermes
    elsewhere). A profile-shaped home (<root>\profiles\<name>) selects that profile under
    <root>. With -HermesProfile / HERMES_PROFILE the target is <hermes-home>\profiles\<profile>;
    the profile `default` is the home itself.

    Symbolic links need Windows Developer Mode or an elevated shell. When they are not
    permitted, a directory junction (no privilege needed) is used instead. Hermes follows
    both.

.PARAMETER HermesHome
    Hermes home directory. Defaults to $env:HERMES_HOME, then the platform default. It must
    be a full path once variables are expanded; relative paths are refused.

.PARAMETER HermesProfile
    Install into this profile instead of the default one. Defaults to $env:HERMES_PROFILE.
    The name must already be canonical, as install.sh requires: 1-64 lowercase ASCII letters
    and digits, with _ or - allowed after the first character, and no padding. `Work` or
    ` work ` is refused (exit code 2) rather than silently rewritten.

.PARAMETER LinkType
    Auto (default) tries a symbolic link and falls back to a junction on Windows.
    SymbolicLink or Junction forces one kind and fails if it is not permitted.

.EXAMPLE
    .\scripts\install.ps1

    Links this checkout into %LOCALAPPDATA%\hermes (or HERMES_HOME).

.EXAMPLE
    .\scripts\install.ps1 -HermesProfile myprofile

    Links this checkout into <hermes-home>\profiles\myprofile.

.EXAMPLE
    .\scripts\install.ps1 -HermesProfile myprofile -WhatIf

    Runs the preflight and shows what would be created, without creating anything.

.NOTES
    Requires PowerShell 7.2 or newer. Exit code 0 on success, 1 when the install is refused
    or fails, 2 for a non-canonical or conflicting profile, and the Hermes CLI's own exit code
    when `plugins enable` fails; refusals are written to stderr. Command lines it prints for
    you to run use PowerShell syntax. Deliberate differences from install.sh are listed in
    docs/operator-guide.md ("Windows installer").
#>
[CmdletBinding(SupportsShouldProcess)]
param(
    [string]$HermesHome = $env:HERMES_HOME,
    [string]$HermesProfile = $env:HERMES_PROFILE,
    [ValidateSet('Auto', 'SymbolicLink', 'Junction')]
    [string]$LinkType = 'Auto'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# Built at runtime so this file stays pure ASCII; the strings below quote log lines that
# contain a real em dash, and users search their logs for them.
$EmDash = [string][char]0x2014
$PathComparison = if ($IsWindows) {
    [StringComparison]::OrdinalIgnoreCase
}
else {
    [StringComparison]::Ordinal
}
[char[]]$PathSeparators = @(
    [IO.Path]::DirectorySeparatorChar, [IO.Path]::AltDirectorySeparatorChar
) | Select-Object -Unique
# $NAME, ${NAME} or %NAME% (name characters as in Python's ntpath.expandvars).
$VariableReference = '\$([A-Za-z0-9_-]+)|\$\{([^}]+)\}|%([^%]+)%'
# install.sh's canonical-profile rule (hermes_cli/main.py _PROFILE_NAME_RE, without the
# trimming and casefolding `hermes -p` does). \z, not $: $ would accept a trailing newline.
$ProfileNamePattern = '^[a-z0-9][a-z0-9_-]{0,63}\z'
$Companion = 'hermes-lcm-x-local-embeddings'
$CompanionSource = "electricsheephq/lcm-x/companions/$Companion"
$CompanionCommit = '5f3848c49456db48bdbf11ed42cace5d9d9823cf'  # the same as in config.py

function Exit-Install {
    # install.sh's `echo ... >&2; exit N`: plain stderr lines and an exit code, not an error
    # record, so shells and CI see the same thing they get from install.sh.
    param([Parameter(Mandatory)][string[]]$Message, [int]$Code = 1)
    foreach ($line in $Message) { [Console]::Error.WriteLine($line) }
    exit $Code
}

function Format-PSLiteral {
    # A single-quoted PowerShell string literal, so a printed command can be pasted as is.
    param([Parameter(Mandatory)][AllowEmptyString()][string]$Value)
    return "'" + $Value.Replace("'", "''") + "'"
}

function Get-HermesCli {
    # The Hermes CLI install.sh's `command -v hermes` would find. Only files Windows can run
    # (an extension listed in PATHEXT) count: an extensionless POSIX shim next to hermes.exe
    # must not be "run" through its file association.
    $runnable = ([string]$env:PATHEXT).Split(';', [StringSplitOptions]::RemoveEmptyEntries)
    foreach ($command in @(Get-Command -Name hermes -CommandType Application -ErrorAction SilentlyContinue)) {
        if (-not $IsWindows -or ($command.Extension -and $runnable -contains $command.Extension)) {
            return $command
        }
    }
    return $null
}

function Get-CheckoutCommit {
    # install.sh's `git -C "$REPO_ROOT" rev-parse HEAD`, accepted only as a full 40-hex SHA.
    $git = Get-Command -Name git -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $git) { return $null }
    # A caller may set $PSNativeCommandUseErrorActionPreference = $true; then a native
    # git failure (exit 128 on a checkout without .git) becomes a terminating error
    # under $ErrorActionPreference = 'Stop' and the $LASTEXITCODE check never runs.
    # Same local override Invoke-HermesCli uses; the exit-code check below stays.
    $PSNativeCommandUseErrorActionPreference = $false
    $output = & $git.Source -C $RepoRoot rev-parse HEAD 2>$null
    if ($LASTEXITCODE -ne 0) { return $null }
    $sha = (@($output) -join "`n").Trim()
    if ($sha -cmatch '^[0-9a-f]{40}\z') { return $sha }
    return $null
}

function Invoke-HermesCli {
    # Runs `hermes -p <profile> <arguments>` with HERMES_HOME set for that call only (install.sh
    # exports it; a PowerShell script would leak it into the caller's session). The CLI's output
    # flows through as the script's own; its exit code lands in $script:HermesExitCode.
    param([Parameter(Mandatory)][string[]]$Arguments)
    $previousHome = [Environment]::GetEnvironmentVariable('HERMES_HOME')
    $env:HERMES_HOME = $HermesHomeDir
    try {
        $PSNativeCommandUseErrorActionPreference = $false
        & $HermesCli.Source -p $InstallProfile @Arguments
        $script:HermesExitCode = $LASTEXITCODE
    }
    finally {
        [Environment]::SetEnvironmentVariable('HERMES_HOME', $previousHome)
    }
}

function Get-ItemOrNull {
    # Get-Item that answers "nothing there" only when nothing is there. Any other failure
    # (access denied, I/O error) still stops the script instead of reading as "absent".
    param([Parameter(Mandatory)][string]$Path)
    try {
        return Get-Item -LiteralPath $Path -Force -ErrorAction Stop
    }
    catch [System.Management.Automation.ItemNotFoundException] {
        return $null
    }
}

function Test-IsLink {
    # A symlink or junction. A hard-linked file also reports a LinkType, but it is just a file,
    # as it is to install.sh's [[ -L ]].
    param([System.IO.FileSystemInfo]$Item)
    return [bool]($Item -and $Item.LinkType -in 'SymbolicLink', 'Junction')
}

function Get-PhysicalPath {
    # Equivalent of `cd <path> && pwd -P`: resolves every link and junction on the way,
    # not just the last component, so two spellings of one directory compare equal.
    param([Parameter(Mandatory)][string]$Path, [int]$Depth = 0)
    if ($Depth -gt 32) { throw "Too many levels of links while resolving: $Path" }
    # The file-system location, so running from HKCU:\ or another provider still works.
    $workingDirectory = $ExecutionContext.SessionState.Path.CurrentFileSystemLocation.ProviderPath
    $full = [IO.Path]::GetFullPath($Path, $workingDirectory)
    $root = [IO.Path]::GetPathRoot($full)
    $parts = $full.Substring($root.Length).Split($PathSeparators, [StringSplitOptions]::RemoveEmptyEntries)
    $current = $root
    foreach ($part in $parts) {
        $current = Join-Path -Path $current -ChildPath $part
        $item = Get-ItemOrNull -Path $current
        if (Test-IsLink $item) {
            $destination = $item.ResolveLinkTarget($false)
            if ($destination) { $current = Get-PhysicalPath -Path $destination.FullName -Depth ($Depth + 1) }
        }
    }
    return $current
}

function Test-SamePath {
    param([Parameter(Mandatory)][string]$Left, [Parameter(Mandatory)][string]$Right)
    return [string]::Equals($Left.TrimEnd($PathSeparators), $Right.TrimEnd($PathSeparators), $PathComparison)
}

function Test-PathOrLink {
    # Like `-e || -L`: true for a dangling link too, which Test-Path can miss.
    param([Parameter(Mandatory)][string]$Path)
    return [bool](Get-ItemOrNull -Path $Path)
}

function Get-DefaultHermesHome {
    # Mirrors hermes_constants._get_platform_default_hermes_home in hermes-agent.
    $suffix = [string]$env:HERMES_DATA_DIR_SUFFIX
    if ($IsWindows) {
        $localAppData = ([string]$env:LOCALAPPDATA).Trim()
        $base = if ($localAppData) { $localAppData } else { Join-Path -Path $HOME -ChildPath 'AppData\Local' }
        return Join-Path -Path $base -ChildPath "hermes$suffix"
    }
    return Join-Path -Path $HOME -ChildPath ".hermes$suffix"
}

function Expand-HermesHome {
    # Hermes runs HERMES_HOME through expanduser(expandvars()) (hermes_constants.py), so do the
    # same: $NAME, ${NAME}, %NAME% and a leading ~. Like Python, a variable that is not defined
    # is left as written; the caller then refuses the result instead of installing somewhere
    # Hermes will never look.
    param([Parameter(Mandatory)][string]$Path)
    $evaluator = [System.Text.RegularExpressions.MatchEvaluator] {
        param($match)
        $groups = @($match.Groups[1].Value, $match.Groups[2].Value, $match.Groups[3].Value)
        $name = $groups | Where-Object { $_ } | Select-Object -First 1
        $value = [Environment]::GetEnvironmentVariable($name)
        if ($null -ne $value) { $value } else { $match.Value }
    }
    $expanded = [regex]::Replace($Path.Trim(), $VariableReference, $evaluator)
    if ($expanded -eq '~' -or $expanded.StartsWith('~/') -or $expanded.StartsWith('~\')) {
        $expanded = $HOME + $expanded.Substring(1)
    }
    return $expanded
}

function Get-LinkNoun {
    # install.sh says "symlink"; on Windows the link may also be a junction, so name it.
    param([Parameter(Mandatory)][System.IO.FileSystemInfo]$Item)
    switch ($Item.LinkType) {
        'SymbolicLink' { return 'symlink' }
        'Junction' { return 'junction' }
        default { return 'link' }
    }
}

function Assert-LinkTargetFree {
    # Refuse anything at $Target that is not already the link (or, for the plugin, the
    # checkout itself) we would create. Mirrors preflight_target in install.sh.
    param(
        [Parameter(Mandatory)][ValidateSet('plugin', 'skill')][string]$Label,
        [Parameter(Mandatory)][string]$Target,
        [Parameter(Mandatory)][string]$Expected
    )
    $item = Get-ItemOrNull -Path $Target
    if (-not $item) { return }

    $prefix = if ($Label -eq 'plugin') { '' } else { 'skill ' }
    if (Test-IsLink $item) {
        # Like install.sh: the canonical path when the link resolves, else the raw link text.
        $current = if (Test-Path -LiteralPath $Target) {
            Get-PhysicalPath -Path $Target
        }
        else {
            [string]$item.Target
        }
        if (-not (Test-SamePath $current $Expected)) {
            Exit-Install @(
                "Refusing to replace existing $prefix$(Get-LinkNoun -Item $item): $Target -> $current"
                'Remove it manually or point it at this checkout before rerunning install.ps1.'
            )
        }
        return
    }
    $isThisCheckout = $Label -eq 'plugin' -and $item.PSIsContainer -and
        (Test-SamePath (Get-PhysicalPath -Path $Target) $Expected)
    if ($isThisCheckout) { return }
    Exit-Install @(
        "Refusing to replace existing ${prefix}path: $Target"
        'Move it aside or remove it manually before rerunning install.ps1.'
    )
}

function New-DirectoryLink {
    # Creates $Path as a link to $Target and returns what happened (Created, Kind, ...), never
    # replacing anything that appeared at $Path after the preflight. New-Item -ItemType
    # SymbolicLink already refuses an existing path. New-Item -ItemType Junction silently
    # replaces an empty directory, so a junction is made under a fresh sibling name and renamed
    # onto $Path; on Windows that rename fails if anything exists there. (Junctions are
    # Windows-only, so the rename never relies on POSIX rename semantics.)
    [CmdletBinding(SupportsShouldProcess)]
    param(
        [Parameter(Mandatory)][string]$Path,
        [Parameter(Mandatory)][string]$Target,
        [Parameter(Mandatory)][ValidateSet('Auto', 'SymbolicLink', 'Junction')][string]$LinkType
    )
    if (-not $PSCmdlet.ShouldProcess($Path, "Create link to $Target")) {
        return [pscustomobject]@{ Path = $Path; Created = $false; Declined = $true; Failures = @() }
    }

    $attempts = switch ($LinkType) {
        'Auto' { if ($IsWindows) { 'SymbolicLink', 'Junction' } else { , 'SymbolicLink' } }
        default { , $LinkType }
    }
    $failures = [System.Collections.Generic.List[string]]::new()
    $symlinkFailure = $null
    foreach ($kind in $attempts) {
        $createAt = if ($kind -eq 'Junction') {
            '{0}.install-{1}' -f $Path, [guid]::NewGuid().ToString('N').Substring(0, 12)
        }
        else {
            $Path
        }
        try {
            $newItem = @{
                ItemType = $kind
                Path = $createAt
                Target = $Target
                ErrorAction = 'Stop'
                WhatIf = $false
                Confirm = $false
            }
            New-Item @newItem | Out-Null
        }
        catch {
            $failures.Add("${kind}: $($_.Exception.Message)")
            # Something appeared at $Path: another link kind would not change that.
            if (Test-PathOrLink $Path) { break }
            if ($kind -eq 'SymbolicLink') { $symlinkFailure = $_.Exception.Message }
            continue
        }
        if ($createAt -ne $Path) {
            try {
                [IO.Directory]::Move($createAt, $Path)
            }
            catch {
                # Something now exists at $Path. Remove only our own link, never recursively.
                $failures.Add("${Path}: $($_.Exception.Message)")
                try {
                    [IO.Directory]::Delete($createAt, $false)
                }
                catch {
                    $failures.Add("The temporary link $createAt is left in place; remove it by hand:" +
                        " $($_.Exception.Message)")
                }
                break
            }
        }
        return [pscustomobject]@{
            Path = $Path
            Created = $true
            Declined = $false
            Kind = $kind
            UsedFallback = ($kind -eq 'Junction' -and $LinkType -eq 'Auto')
            SymlinkFailure = $symlinkFailure
            Failures = @()
        }
    }
    return [pscustomobject]@{
        Path = $Path; Created = $false; Declined = $false; SymlinkFailure = $symlinkFailure; Failures = $failures
    }
}

$RepoRoot = Get-PhysicalPath -Path (Join-Path -Path $PSScriptRoot -ChildPath '..')

# An empty environment variable means "not set", as in install.sh and Hermes. An explicitly
# passed blank value is almost always an empty script variable, and silently falling back to
# the default home or profile would install somewhere the caller did not ask for.
foreach ($name in 'HermesHome', 'HermesProfile') {
    if ($PSBoundParameters.ContainsKey($name) -and [string]::IsNullOrWhiteSpace($PSBoundParameters[$name])) {
        Exit-Install @(
            "-$name was passed an empty value."
            "Omit -$name to use the default, or pass a value."
        )
    }
}

if ([string]::IsNullOrWhiteSpace($HermesHome)) {
    $HermesHomeDir = Get-DefaultHermesHome
}
else {
    $HermesHomeDir = Expand-HermesHome $HermesHome
    # A relative or half-expanded home would be resolved against this shell's directory, not
    # wherever Hermes runs, and the install would quietly land where Hermes never looks.
    # Messages echo the value as given, not the expansion, so no other variable's value is printed.
    if ([regex]::IsMatch($HermesHomeDir, $VariableReference)) {
        Exit-Install @(
            "HERMES_HOME still refers to an undefined variable after expansion: $HermesHome"
            'Define the variable, or pass a full path to -HermesHome.'
        )
    }
    # IsPathFullyQualified also accepts device paths (\\?\, \\.\) and even \?\x, which
    # GetFullPath turns into C:\?\x; only a drive root or a UNC share is a real home.
    $homeRoot = [IO.Path]::GetPathRoot($HermesHomeDir)
    $realRoot = if ($IsWindows) { '^([A-Za-z]:[\\/]|\\\\[^\\?.][^\\]*\\[^\\]+)$' } else { '^/$' }
    $isFullPath = [IO.Path]::IsPathFullyQualified($HermesHomeDir) -and $homeRoot -match $realRoot
    if (-not $isFullPath) {
        Exit-Install @(
            "HERMES_HOME must be a full path (for example C:\Users\you\hermes), got: $HermesHome"
            'Relative paths, drive-relative paths such as C:hermes, and device paths such as \\?\ are refused.'
        )
    }
}
$HermesHomeDir = [IO.Path]::GetFullPath($HermesHomeDir)

# Like install.sh: any non-empty HERMES_PROFILE selects a profile, else `default`.
$InstallProfile = if ($HermesProfile.Length -gt 0) { $HermesProfile } else { 'default' }
# A profile-shaped home, <root>\profiles\<name>, selects that profile under <root>. (Windows
# path names are case-insensitive, so `Profiles` is the same directory and counts too.)
$homeTrimmed = $HermesHomeDir.TrimEnd($PathSeparators)
$homeParent = Split-Path -Parent $homeTrimmed
if ($homeParent -and [string]::Equals((Split-Path -Leaf $homeParent), 'profiles', $PathComparison)) {
    $homeProfile = Split-Path -Leaf $homeTrimmed
    $installRoot = Split-Path -Parent $homeParent
    if ($HermesProfile.Length -gt 0 -and $HermesProfile -cne $homeProfile) {
        Exit-Install -Code 2 @(
            ("Conflicting profile selection: HERMES_HOME=$(Format-PSLiteral $HermesHomeDir) selects" +
                " $(Format-PSLiteral $homeProfile) but HERMES_PROFILE=$(Format-PSLiteral $HermesProfile)." +
                " Use .\scripts\install.ps1 -HermesHome $(Format-PSLiteral $installRoot)" +
                " -HermesProfile $(Format-PSLiteral $HermesProfile), or" +
                " .\scripts\install.ps1 -HermesHome $(Format-PSLiteral $HermesHomeDir) alone.")
        )
    }
    $HermesHomeDir = $installRoot
    $InstallProfile = $homeProfile
}
# The host strips and casefolds aliases; require the canonical ASCII spelling before choosing
# paths so enablement and the legacy guard use the same home. Validating also matters for
# safety: Path.Combine silently drops the home for a rooted value such as D:\x or \\host\share.
if ($InstallProfile -cnotmatch $ProfileNamePattern) {
    Exit-Install -Code 2 @(
        'HERMES_PROFILE must be canonical: 1-64 lowercase ASCII letters/digits, with _ or - after the first character; no padding.'
        ('Use .\scripts\install.ps1 -HermesProfile default instead of Default;' +
            ' use .\scripts\install.ps1 -HermesProfile work instead of padded Work.')
    )
}
# What the printed hints tell you to run: the PowerShell spelling of install.sh's
# `HERMES_HOME=<home> hermes -p <profile>`.
$HermesCommand = "`$env:HERMES_HOME=$(Format-PSLiteral $HermesHomeDir); hermes -p $InstallProfile"
$TargetRoot = if ($InstallProfile -ceq 'default') {
    $HermesHomeDir
}
else {
    [IO.Path]::Combine($HermesHomeDir, 'profiles', $InstallProfile)
}

$PluginTarget = [IO.Path]::Combine($TargetRoot, 'plugins', 'hermes-lcm-x')
$SkillSource = [IO.Path]::Combine($RepoRoot, 'skills', 'hermes-lcm')
$SkillTarget = [IO.Path]::Combine($TargetRoot, 'skills', 'hermes-lcm-x')
$ConfigFile = Join-Path -Path $TargetRoot -ChildPath 'config.yaml'

if (-not (Test-Path -LiteralPath $SkillSource -PathType Container)) {
    Exit-Install @(
        "Bundled skill not found: $SkillSource"
        'Run install.ps1 from a complete LCM-X checkout.'
    )
}
$SkillSourcePhysical = Get-PhysicalPath -Path $SkillSource

# LCM-X 0.23.x and earlier installed as plugins/hermes-lcm (#471). Hermes matches
# plugins.enabled against the manifest name, not the directory, so an existing link to
# this checkout is reused instead of adding a second copy that would register the engine
# twice. The link setup never deletes files; host verbs own enablement.
$LegacyPluginTarget = [IO.Path]::Combine($TargetRoot, 'plugins', 'hermes-lcm')
$LegacySkillTarget = [IO.Path]::Combine($TargetRoot, 'skills', 'hermes-lcm')
$LegacyLeftovers = [System.Collections.Generic.List[string]]::new()
$LegacyPluginSeparate = $false
$UsingLegacyPlugin = $false
if (Test-Path -LiteralPath $LegacyPluginTarget -PathType Container) {
    if (Test-SamePath (Get-PhysicalPath -Path $LegacyPluginTarget) $RepoRoot) {
        $PluginTarget = $LegacyPluginTarget
        $UsingLegacyPlugin = $true
    }
    else {
        $LegacyPluginSeparate = $true
        $LegacyLeftovers.Add($LegacyPluginTarget)
    }
}
if (Test-Path -LiteralPath $LegacySkillTarget -PathType Container) {
    if (Test-SamePath (Get-PhysicalPath -Path $LegacySkillTarget) $SkillSourcePhysical) {
        $SkillTarget = $LegacySkillTarget
    }
    else {
        $LegacyLeftovers.Add($LegacySkillTarget)
    }
}
$LegacyConfig = $false
if (Test-Path -LiteralPath $ConfigFile -PathType Leaf) {
    # Same two patterns as install.sh: the bare name hermes-lcm (not hermes-lcm-x), or the
    # legacy `engine: lcm` selector.
    $legacyNamePattern = '(^|[^A-Za-z0-9_-])hermes-lcm([^A-Za-z0-9_-]|$)'
    $legacyEnginePattern = '^\s*engine:\s*["'']?lcm["'']?\s*(#.*)?$'
    try {
        foreach ($line in Get-Content -LiteralPath $ConfigFile -Encoding utf8) {
            if ($line -cmatch $legacyNamePattern -or $line -cmatch $legacyEnginePattern) {
                $LegacyConfig = $true
                break
            }
        }
    }
    catch {
        # install.sh's grep reports the read error on stderr and the install goes on without
        # legacy-config detection; do the same rather than refusing an install it allows.
        [Console]::Error.WriteLine("install.ps1: ${ConfigFile}: $($_.Exception.Message)")
        [Console]::Error.WriteLine(
            'install.ps1: could not check it for the pre-0.24 name hermes-lcm or context.engine: lcm;' +
            ' if it uses either, follow "Migrate from hermes-lcm" in docs/operator-guide.md.')
    }
}

Assert-LinkTargetFree -Label plugin -Target $PluginTarget -Expected $RepoRoot
Assert-LinkTargetFree -Label skill -Target $SkillTarget -Expected $SkillSourcePhysical

# Every change below asks ShouldProcess here, at script scope, so -WhatIf lists it and a
# "Yes to All" at one -Confirm prompt carries over to the rest.
$CreatedPaths = [System.Collections.Generic.List[string]]::new()
$DeclinedPaths = [System.Collections.Generic.List[string]]::new()
foreach ($parent in @((Split-Path -Parent $PluginTarget), (Split-Path -Parent $SkillTarget))) {
    if (Test-Path -LiteralPath $parent -PathType Container) { continue }
    if ($PSCmdlet.ShouldProcess($parent, 'Create directory')) {
        # Like mkdir -p: creates every missing parent and treats the path literally.
        [void][IO.Directory]::CreateDirectory($parent)
        $CreatedPaths.Add($parent)
    }
    elseif (-not $WhatIfPreference) {
        $DeclinedPaths.Add($parent)
    }
}

$CreatedLinks = [System.Collections.Generic.List[object]]::new()
foreach ($link in @(
        @{ Path = $PluginTarget; Target = $RepoRoot },
        @{ Path = $SkillTarget; Target = $SkillSource })) {
    if (Test-PathOrLink $link.Path) { continue }
    $declinedParent = $DeclinedPaths -contains (Split-Path -Parent $link.Path)
    if ($declinedParent -or -not $PSCmdlet.ShouldProcess($link.Path, "Create link to $($link.Target)")) {
        # New-Item would create a declined parent directory on its own, so skip the link too.
        if (-not $WhatIfPreference) { $DeclinedPaths.Add($link.Path) }
        continue
    }
    $result = New-DirectoryLink -Path $link.Path -Target $link.Target -LinkType $LinkType -Confirm:$false
    if ($result.Created) {
        $CreatedLinks.Add($result)
        $CreatedPaths.Add($result.Path)
        continue
    }
    $failure = [System.Collections.Generic.List[string]]::new()
    $failure.Add("Could not link $($link.Path) -> $($link.Target)")
    $failure.AddRange([string[]]@($result.Failures))
    if ($result.SymlinkFailure) {
        $failure.Add('On Windows, enable Developer Mode (Settings > System > For developers) or run from an' +
            ' elevated shell to allow symbolic links.')
    }
    if ($CreatedPaths.Count -gt 0) {
        $failure.Add('Created before the failure and left in place:')
        $CreatedPaths | ForEach-Object { $failure.Add("  $_") }
    }
    Exit-Install $failure.ToArray()
}

if ($DeclinedPaths.Count -gt 0) {
    $cancelled = [System.Collections.Generic.List[string]]::new()
    $cancelled.Add('Install cancelled at a confirmation prompt. Not created:')
    $DeclinedPaths | ForEach-Object { $cancelled.Add("  $_") }
    if ($CreatedPaths.Count -gt 0) {
        $cancelled.Add('Created before cancelling and left in place:')
        $CreatedPaths | ForEach-Object { $cancelled.Add("  $_") }
    }
    Exit-Install $cancelled.ToArray()
}

if (-not $WhatIfPreference) {
    # Confirm what is there now. If something else appeared at a target between the preflight
    # and the create above, creation was skipped; do not report success for it.
    foreach ($check in @(
            @{ Label = 'plugin'; Target = $PluginTarget; Expected = $RepoRoot },
            @{ Label = 'skill'; Target = $SkillTarget; Expected = $SkillSourcePhysical })) {
        if (-not (Test-PathOrLink $check.Target)) {
            Exit-Install "Install verification failed: $($check.Target) does not exist."
        }
        Assert-LinkTargetFree -Label $check.Label -Target $check.Target -Expected $check.Expected
    }
}

# Core stays linked and dependency-free. Only the host's install verb owns the companion's
# dependency-consent prompt; neither a console nor this script is consent. Each CLI call asks
# ShouldProcess, so -WhatIf lists it and -Confirm can skip it.
$HermesCli = Get-HermesCli
$script:HermesExitCode = 0
if ($HermesCli) {
    if (-not $LegacyPluginSeparate) {
        if ($PSCmdlet.ShouldProcess("hermes -p $InstallProfile plugins enable hermes-lcm-x", 'Run')) {
            Invoke-HermesCli -Arguments @('plugins', 'enable', 'hermes-lcm-x')
            # install.sh runs under `set -e`: a failed enable ends the install with its exit code.
            if ($script:HermesExitCode -ne 0) { exit $script:HermesExitCode }
        }
    }
    else {
        'Separate older copy preserved; migrate below before enabling hermes-lcm-x.'
    }
    # Both supported host pins accept repository subdirectories, not local dirs. An explicit
    # pinned install moves with install --force --ref, never update.
    $CompanionTarget = [IO.Path]::Combine($TargetRoot, 'plugins', $Companion)
    $LcmXRef = Get-CheckoutCommit
    $companionItem = Get-ItemOrNull -Path $CompanionTarget
    if (-not $LcmXRef) {
        "This copy has no Git commit to pin the optional companion to. Retry: $HermesCommand plugins install $CompanionSource --ref $CompanionCommit --enable"
    }
    elseif (Test-IsLink $companionItem) {
        "Preserving companion $(Get-LinkNoun -Item $companionItem): $CompanionTarget"
        'This host cannot replace an external symlink. Move only this link aside by hand,'
        'keeping its target intact, then run:'
        "  $HermesCommand plugins install $CompanionSource --ref $LcmXRef"
    }
    elseif ($companionItem) {
        "Companion already present; preserving $CompanionTarget. To replace explicitly:"
        "  $HermesCommand plugins install $CompanionSource --force --ref $LcmXRef"
    }
    elseif ($PSCmdlet.ShouldProcess("hermes -p $InstallProfile plugins install $CompanionSource --ref $LcmXRef", 'Run')) {
        Invoke-HermesCli -Arguments @('plugins', 'install', $CompanionSource, '--ref', $LcmXRef)
        if ($script:HermesExitCode -ne 0) {
            "Optional companion install failed. Retry: $HermesCommand plugins install $CompanionSource --ref $LcmXRef"
        }
    }
}
else {
    "Hermes CLI unavailable; after installing Hermes and checking legacy migration, run: $HermesCommand plugins enable hermes-lcm-x"
    "Then run: $HermesCommand plugins install $CompanionSource --ref $CompanionCommit --enable"
}
"If the companion is disabled, run: $HermesCommand plugins enable $Companion"

$InstalledHeading = if ($WhatIfPreference) { 'What if: hermes-lcm-x would be installed at:' } else {
    'Installed hermes-lcm-x at:'
}
@"
$InstalledHeading
  $PluginTarget

Discoverable skill:
  $SkillTarget

Activation requires both:

plugins:
  enabled:
    - hermes-lcm-x

context:
  engine: lcm-x

Verification:
  1. Restart Hermes.
  2. Run: $HermesCommand plugins list
  3. Confirm the plugin list includes hermes-lcm-x and the selected context engine is lcm-x.
  4. Confirm the available skills include hermes-lcm.
"@

$Fallback = $CreatedLinks | Where-Object { $_.UsedFallback } | Select-Object -First 1
if ($Fallback) {
    @"

Note: a symbolic link could not be created, so a directory junction was used instead
(Hermes follows both). Reason: $($Fallback.SymlinkFailure)
Symbolic links need Windows Developer Mode (or an elevated shell) and a path under 260 characters.
"@
}

if ($LegacyConfig -or $UsingLegacyPlugin -or $LegacyLeftovers.Count -gt 0) {
    @"

MIGRATION from hermes-lcm (LCM-X 0.23.x and earlier) - BREAKING in 0.24.0.
install.ps1 leaves a separate older copy's enablement unchanged and deletes nothing.
Run exactly one LCM copy, and change the config while Hermes is stopped:
  1. Stop Hermes.
  2. In $ConfigFile replace hermes-lcm with hermes-lcm-x
     in plugins.enabled and set context.engine: lcm-x. The legacy
     context.engine: lcm still works but logs a deprecation warning.
"@
    if ($LegacyPluginSeparate) {
        @"
     Do NOT keep both names enabled: a separate older copy is installed at
       $LegacyPluginTarget
     and would load too (LCM-X then stays inert and is not running).
"@
    }
    elseif ($UsingLegacyPlugin) {
        '     plugins/hermes-lcm is this checkout, so also keeping hermes-lcm listed is harmless.'
    }
    @"
  3. Start Hermes; confirm '$HermesCommand plugins list' shows hermes-lcm-x enabled and the log shows
     "LCM plugin loaded $EmDash lossless context management active".
"@
    if ($LegacyLeftovers.Count -gt 0) {
        '  4. Later, after verifying, remove the old copy by hand (keep it until'
        '     then for rollback):'
        foreach ($leftover in $LegacyLeftovers) { "       $leftover" }
    }
    @"
If the config is not updated, Hermes logs "Context engine 'lcm' not found $EmDash
falling back to built-in compressor" and runs without LCM-X. The existing lcm.db
is untouched, but turns handled while Hermes runs without LCM-X are not in
lcm.db and their compacted content may not be recoverable. Update the config
before restarting Hermes after the update.
"@
}

# Success. Explicit, because a script that just ends leaves the last native exit code
# (git rev-parse in a checkout without a commit: 128; a failed optional companion install)
# in $LASTEXITCODE, and a caller running `& .\scripts\install.ps1` would read that as failure.
exit 0
