"""Static data-safety checklists per category and path."""

CHECKLISTS = {
    "phone": [
        "Back up photos, contacts, and personal data to cloud or external storage.",
        "Sign out of your Google or Apple account and turn off Find My Device / Activation Lock.",
        "Remove SIM card and microSD memory card.",
        "Perform a full factory reset to securely wipe user data.",
    ],
    "tablet": [
        "Back up photos, contacts, and personal data to cloud or external storage.",
        "Sign out of your Google or Apple account and turn off Find My Device / Activation Lock.",
        "Remove SIM card and microSD memory card.",
        "Perform a full factory reset to securely wipe user data.",
    ],
    "laptop": [
        "Back up your personal files and documents to external drive or cloud storage.",
        "Sign out of all user accounts, email profiles, and web browsers.",
        "Deauthorise paid software and DRM licenses (e.g. Adobe, Microsoft Office).",
        "Reset the operating system using the secure drive-cleaning / wipe option.",
    ],
    "accessory": [
        "Unpair the accessory from all connected phones, computers, and devices.",
    ],
    "other": [
        "Unpair the device and disconnect any accounts or personal pairings.",
    ],
    "ssd": [
        "This storage drive may still contain your personal files and data.",
        "Wipe the drive securely using disk wipe software, or request the parts buyer wipe it in front of you.",
    ],
    "other_part": [
        "No personal data stored on this component.",
    ],
}


def get_checklist(category: str | None, input_type: str = "device", part_type: str | None = None, path: str | None = None) -> list[str]:
    """Retrieve data safety checklist items based on category, part, or harvest path."""
    # harvest_parts path always uses device checklist because storage goes to parts buyer
    if input_type == "part":
        if part_type == "ssd":
            return CHECKLISTS["ssd"]
        return CHECKLISTS["other_part"]

    cat = (category or "other").lower()
    return CHECKLISTS.get(cat, CHECKLISTS["other"])

