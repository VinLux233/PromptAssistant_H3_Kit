from .nodes import (
    DirectorAssetPicker,
    DirectorAssetSaver,
    DirectorLoadRefImage,
    DirectorManifestBrowser,
    DirectorRoughCutPreview,
    DirectorShotPicker,
    DirectorVideoArchive,
)

NODE_CLASS_MAPPINGS = {
    "DirectorManifestBrowser": DirectorManifestBrowser,
    "DirectorAssetPicker": DirectorAssetPicker,
    "DirectorShotPicker": DirectorShotPicker,
    "DirectorAssetSaver": DirectorAssetSaver,
    "DirectorLoadRefImage": DirectorLoadRefImage,
    "DirectorRoughCutPreview": DirectorRoughCutPreview,
    "DirectorVideoArchive": DirectorVideoArchive,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DirectorManifestBrowser": "Director Manifest Browser",
    "DirectorAssetPicker": "Director Asset Picker",
    "DirectorShotPicker": "Director Shot Picker",
    "DirectorAssetSaver": "Director Asset Saver",
    "DirectorLoadRefImage": "Director Load Ref Image",
    "DirectorRoughCutPreview": "Director Rough Cut Preview",
    "DirectorVideoArchive": "Director Video Archive",
}

WEB_DIRECTORY = "./web"

try:
    from .bridge_routes import register_bridge_routes as _register_bridge_routes

    _register_bridge_routes()
except Exception:
    # Offline / pure-Python unit test environments do not have ComfyUI PromptServer.
    pass

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "WEB_DIRECTORY",
]
