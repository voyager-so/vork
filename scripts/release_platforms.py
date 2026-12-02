"""Platform selection for GitHub release archives."""

PLATFORMS = ('linux-x64', 'windows-x64', 'darwin-arm64')
WINDOWS = 'windows-x64'


def manifest_platforms(manifest):
    """Full releases may omit platforms, including manifests already published."""
    platforms = manifest.get('platforms', list(PLATFORMS))
    if (not isinstance(platforms, list) or not platforms
            or any(platform not in PLATFORMS for platform in platforms)
            or len(platforms) != len(set(platforms))):
        raise ValueError('tested manifest platforms must be a nonempty list of distinct release platforms')
    return tuple(platform for platform in PLATFORMS if platform in platforms)


def archive_platform(name):
    for platform in PLATFORMS:
        if name.endswith((f'-{platform}.tar.gz', f'-{platform}.tar.xz', f'-{platform}.zip')):
            return platform
    return None
