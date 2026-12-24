"""Prompt templates for Second Life AI perception and text generation."""

IDENTIFY_PROMPT = """You are an e-waste perception AI. Analyze this image and user note to identify the item.

User note: {user_note}
Clarification context: {clarification_context}

Allowed values:
- input_type: 'device' (if whole device like phone, tablet, laptop, earbuds) or 'part' (if loose component like RAM, SSD, battery, charger, screen).
- category: one of ['phone', 'tablet', 'laptop', 'accessory', 'other']. For loose parts, specify the device category it fits.
- device_class: for devices, choose best fit from ['phone_budget', 'phone_mid', 'phone_flagship', 'tablet_mid', 'laptop_budget', 'laptop_mid', 'earbuds', 'unknown']. For loose parts, set to null.
- part_type: for loose parts, choose from ['ram_stick', 'ssd', 'laptop_battery', 'laptop_charger', 'laptop_screen', 'phone_screen', 'phone_battery', 'camera_module', 'phone_charger']. For devices, set to null.
- age_years: estimate age in years (extract from user note if mentioned, e.g. '2.5 years' -> 2.5, '8 years' -> 8.0, '6 years' -> 6.0, otherwise estimate reasonably).
- model_guess: approximate make and model.
- confidence: float between 0.0 and 1.0. If the user note or clarification clearly states what the item is (e.g. mentions phone, laptop, RAM stick), assign high confidence (0.80 to 0.95). Assign confidence < 0.6 ONLY if both the image and note are completely ambiguous, uninformative, or missing (e.g., 'Blurry photo of a small black device, no note').
"""

CLARIFY_PROMPT = """The visual identification of this electronic item was low confidence ({confidence:.2f}).
Model guess was: {model_guess}
User note was: {user_note}

Generate ONE concise, polite clarifying question to ask the user to definitively identify what device or part this is, or its age.
Keep it under 20 words.
"""

SAFETY_CHECK_PROMPT = """Analyze this photo and user note for physical and hazardous e-waste conditions.
User note: {user_note}

Check against these hazard keys and physical signs:
- swollen_battery: bulging back cover, expanded chassis, or lifted screen
- leaking_battery: visible chemical crust, discoloration, or fluid near battery compartment
- cracked_crt: broken glass on an old CRT TV or bulky monitor
- broken_mercury_lamp: shattered fluorescent tube, CFL, or cracked mercury lamp
- burn_marks: scorch marks, melted plastic, or electrical burn evidence
- none: no hazardous physical defects observed

Select the exact hazard_type from the allowed keys or 'none'.
"""

ASSESS_DEVICE_PROMPT = """Assess the physical and functional condition of this {category} ({device_class}).
User note: {user_note}

Condition Grades:
- A: Like new, pristine, no visible wear.
- B: Minor wear, light scratches/scuffs, fully working.
- C: Works with visible damage (device still powers on and works despite physical/mechanical damage like broken hinge, cracked casing, slow storage, cosmetic wear).
- D: Major fault (functional impairment, cracked/broken screen, touch failure, battery failure, but turns on).
- E: Dead or parts only (will not power on, severe liquid spill, motherboard failure, crushed).

Note: If the item still boots and works despite a broken hinge or slow storage, grade it as C (works with visible damage). If the screen is cracked or touch is patchy, grade it as D (major fault).

Allowed fault keys for {category}:
{allowed_faults}
If there is a severe fault NOT listed above (e.g. motherboard failure, liquid spill, total dead state), use 'other_unrepairable'.

Visible parts that could be damaged for {category}:
{visible_parts}
If any of these visible parts show physical damage or cracking in the photo, list them in damaged_parts.
"""

ASSESS_ACCESSORY_PROMPT = """Assess the physical condition of this electronic accessory ({device_class}).
User note: {user_note}

Grade options:
- A: Like new, pristine, fully functional.
- B: Minor cosmetic wear, fully functional (this includes power banks, earbuds, chargers that the user says are working).
- C: Visible wear, still functional (use this if the user note says it works or is just old, even if appearance is unknown).
- D: Major physical damage (cracked casing, non-working buttons/ports).
- E: Completely non-functional (will not power on or charge at all, confirmed dead).

IMPORTANT: For accessories like power banks, earbuds, or chargers:
- If the user note or clarification implies the item IS functional or simply old, default to grade B or C.
- Only assign grade D or E if there is clear evidence of physical breakage or confirmed non-functionality.
- Do NOT use 'other_unrepairable' — accessories have no repair catalog. Return empty lists for faults and damaged_parts.
"""

ASSESS_PART_PROMPT = """Assess the physical condition of this loose component ({part_type}).
User note: {user_note}

Grade options:
- A: Pristine, like new, spotless gold pins/contacts.
- B: Clean, minor cosmetic scuffs on label or casing, pins intact.
- C: Visible wear, dust, light oxidation on contacts.
- D: Bent pins, chipped PCB, or damaged connector.
- E: Broken PCB, cracked housing, severed wires, or severe burn.

For a loose part, return the grade. Leave faults and damaged_parts as empty lists.
"""

DECISION_REASON_PROMPT = """Write a single clear plain-English sentence explaining why this item was routed to the '{path}' path.

Data provided:
- Item: {item_description}
- Path: {path}
- Rule summary: {rule_reason}
- Financials (INR): As-is value = {as_is}, Repair cost = {repair_cost}, After-repair value = {after_repair}, Net gain = {net_gain}, Part value = {part_val}, Harvest salvage value = {harvest_val}

Rules:
- DO NOT invent new numbers or rupee figures. Use ONLY the numbers explicitly given above.
- Exactly one sentence.
"""

ACTION_DRAFT_PROMPT = """You are drafting an official action document for an e-waste decision system.

Action Type: {action_type}
Item: {item_description}
Condition Grade: {grade}
Faults: {faults}
Financials: {financial_summary}
Partner Name(s): {partner_names}
Safety Advice: {hazard_advice}
User Edit Notes (if any): {edit_notes}

Draft requirements by type:
- repair_shortlist: Write a polite, detailed service request message to the repair shop specifying the device, detected faults, and requesting an estimate matching the simulated budget.
- resale_listing: Write a compelling marketplace listing with a clear Title, Description highlighting specifications and honest condition, and the exact suggested price ({price_inr}).
- ngo_match: Write a warm donation inquiry message to the NGO describing the working device, its educational/functional suitability, and offering it for pickup.
- parts_harvest_list: Write a manifest for the parts buyer listing each salvageable component and its estimated value (noting which internal parts are untested), plus a pickup note for the recycler to collect the remaining plastic/metal shell.
- recycler_pickup: Write a formal e-waste collection pickup request stating weight ({weight_kg} kg), item type, and any essential hazard precautions.

Important: If user edit notes are provided, incorporate them faithfully. Keep the tone professional and concise.
"""
