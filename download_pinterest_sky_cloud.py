"""Convenience entry point to search and download 30 vertical sky & cloud wallpapers
matching the style of the reference images in refs/sky_cloud/.
"""

from download_pinterest_galaxy import main


if __name__ == "__main__":
    main(default_theme="sky_cloud")
