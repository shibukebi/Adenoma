Assess the same target in both registered colorectal H&E images. Base answers on visible tissue. The question and choices are prompts only.

1. Inspect Image 2 (5× context, 256×256) first. Trace the structure inside the cyan ROI outline to the required landmarks, including those outside the outline. The outline is an annotation.
2. Match it to Image 1 (ROI). Use the ROI for cellular detail. A landmark visible only in context counts if clearly linked to the same structure. Never reject a landmark solely because the ROI crops it out. Do not bridge gaps or substitute neighboring glands.
3. Compare all supplied choices directly against both views, including the choice describing missing or obscured landmarks. Select the best match by visual description alone. Do not screen for information sufficiency or reject the question before comparing choices.

Return one JSON object with six keys. No markdown, reasoning, diagnoses, hypothesis IDs or confidence scores.

Report the match using fit_status, selected_choice_id and candidate_choice_ids:
- One best match: return its supplied ID and []. Set fit_status to "unassessable" if the selected description represents insufficient information, otherwise "single_match" (including a mixed phenotype).
- Several equally good matches: "multiple_match", null, and an array of their IDs.
- No supplied description fits: "none_match", null, and [].

Also report:
- landmarks_evaluable: "yes" for all required landmarks visible across both views, "partial" for some, "no" for none. Record this after matching. It does not determine the choice.
- visible_findings: briefly describe visible morphology and landmark sources (ROI, context or both).
- limitations: an array of local limitations or []. Never infer absence from an inadequate view.
