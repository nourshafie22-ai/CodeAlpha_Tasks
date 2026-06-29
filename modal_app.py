import modal

app = modal.App("skin-cancer-detector-screening")

collected_images_volume = modal.Volume.from_name(
    "skin-cancer-collected-images",
    create_if_missing=True
)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "torchvision",
        "gradio",
        "pillow",
        "numpy",
        "fastapi[standard]",
        "reportlab"
    )
    .add_local_file(
        "best_model_final.pth",
        remote_path="/root/best_model_final.pth"
    )
)

@app.function(
    image=image,
    min_containers=1,
    scaledown_window=60 * 20,
    max_containers=1,
    volumes={"/collected_images": collected_images_volume},
)
@modal.asgi_app()
def gradio_app():
    import os
    import csv
    import tempfile
    from datetime import datetime

    import torch
    import torch.nn as nn
    import torchvision.models as models
    import torchvision.transforms as transforms
    import gradio as gr
    import numpy as np
    from PIL import Image
    from fastapi import FastAPI

    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle,
        Image as ReportLabImage,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -----------------------------
    # Build old binary model
    # -----------------------------
    model = models.mobilenet_v2(weights=None)

    for param in model.parameters():
        param.requires_grad = False

    # Same as your old Step 7
    for param in model.features[-4:].parameters():
        param.requires_grad = True

    model.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.last_channel, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, 1),
        nn.Sigmoid()
    )

    model.load_state_dict(
        torch.load("/root/best_model_final.pth", map_location=device)
    )

    model = model.to(device)
    model.eval()

    # Same validation/test transforms from Colab
    val_test_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    # -----------------------------
    # Doctor Mode educational logic
    # -----------------------------
    def symptom_type_education(checklist_items):
        selected = set(checklist_items)

        scores = {
            "Melanoma-like warning pattern": 0,
            "Basal cell carcinoma-like warning pattern": 0,
            "Squamous cell carcinoma-like warning pattern": 0,
            "Kaposi sarcoma-like warning pattern": 0,
            "Skin lymphoma-like warning pattern": 0,
            "Merkel cell carcinoma-like warning pattern": 0,
            "Actinic keratosis / precancerous-like pattern": 0,
        }

        reasons = {key: [] for key in scores.keys()}

        pattern_maps = {
            "Melanoma-like warning pattern": {
                "Asymmetry": 1,
                "Irregular border": 1,
                "Multiple colors": 1,
                "Diameter larger than 6 mm": 1,
                "Changing size, shape, or color": 2,
                "New or rapidly changing mole": 2,
                "Dark black or very dark lesion": 1,
            },
            "Basal cell carcinoma-like warning pattern": {
                "Shiny or pearly bump": 2,
                "Pink or reddish growth": 1,
                "Open sore that does not heal": 2,
                "Bleeding": 1,
                "Crusting": 1,
                "Visible tiny blood vessels": 2,
                "Scar-like white or waxy area": 2,
            },
            "Squamous cell carcinoma-like warning pattern": {
                "Rough or scaly patch": 2,
                "Wart-like growth": 2,
                "Firm red bump": 2,
                "Open sore that does not heal": 1,
                "Bleeding": 1,
                "Crusting": 1,
                "Tender or painful lesion": 1,
            },
            "Kaposi sarcoma-like warning pattern": {
                "Purple, red, or brown spots": 3,
                "Dark patches or plaques": 2,
                "Painless skin lesions": 2,
                "Swelling around the lesion": 1,
                "Lesions inside the mouth": 2,
                "Multiple lesions in different areas": 1,
            },
            "Skin lymphoma-like warning pattern": {
                "Persistent rash-like lesion": 3,
                "Red or purple patches": 2,
                "Scaly itchy patches": 2,
                "Raised plaques": 2,
                "Itching or pain": 1,
                "Lesion in areas not exposed to sun": 1,
                "Swollen lymph nodes": 2,
            },
            "Merkel cell carcinoma-like warning pattern": {
                "Fast-growing painless bump": 3,
                "Firm red, pink, or purple nodule": 2,
                "New rapidly growing lesion": 2,
                "Painless skin lesions": 1,
            },
            "Actinic keratosis / precancerous-like pattern": {
                "Rough or scaly patch": 2,
                "Dry crusty spot": 2,
                "Pink or reddish growth": 1,
                "Lesion on sun-exposed area": 2,
                "Tender or painful lesion": 1,
            },
        }

        for pattern, symptom_map in pattern_maps.items():
            for symptom, weight in symptom_map.items():
                if symptom in selected:
                    scores[pattern] += weight
                    reasons[pattern].append(symptom)

        likely_pattern = max(scores, key=scores.get)
        top_score = scores[likely_pattern]

        if top_score == 0:
            return (
                "No clear symptom-based pattern",
                "No specific symptoms were selected, so the app cannot suggest an educational warning pattern."
            )

        matched_reasons = ", ".join(reasons[likely_pattern])

        explanations = {
            "Melanoma-like warning pattern": (
                "The selected symptoms are most similar to a melanoma-like warning pattern. "
                "Melanoma is commonly discussed using the ABCDE rule: asymmetry, border irregularity, color variation, diameter, and evolution/change over time."
            ),
            "Basal cell carcinoma-like warning pattern": (
                "The selected symptoms are most similar to a basal cell carcinoma-like warning pattern. "
                "Basal cell carcinoma may appear as a shiny or pearly bump, pink growth, visible tiny blood vessels, a non-healing sore, bleeding, crusting, or a waxy scar-like area."
            ),
            "Squamous cell carcinoma-like warning pattern": (
                "The selected symptoms are most similar to a squamous cell carcinoma-like warning pattern. "
                "Squamous cell carcinoma may appear as a rough or scaly patch, firm red bump, wart-like growth, crusting, bleeding, tenderness, or a sore that does not heal."
            ),
            "Kaposi sarcoma-like warning pattern": (
                "The selected symptoms are most similar to a Kaposi sarcoma-like warning pattern. "
                "Kaposi sarcoma may appear as purple, red, brown, or dark skin spots, patches, plaques, or nodules. It may also appear inside the mouth and may be associated with swelling."
            ),
            "Skin lymphoma-like warning pattern": (
                "The selected symptoms are most similar to a skin lymphoma-like warning pattern. "
                "Skin lymphoma may appear as persistent rash-like lesions, red or purple patches, itchy or scaly patches, plaques, or lesions that resemble eczema or psoriasis."
            ),
            "Merkel cell carcinoma-like warning pattern": (
                "The selected symptoms are most similar to a Merkel cell carcinoma-like warning pattern. "
                "Merkel cell carcinoma may appear as a fast-growing, firm, painless red, pink, purple, or skin-colored bump."
            ),
            "Actinic keratosis / precancerous-like pattern": (
                "The selected symptoms are most similar to an actinic keratosis or precancerous-like pattern. "
                "Actinic keratosis may appear as rough, dry, crusty, or scaly spots, often on sun-exposed skin."
            ),
        }

        explanation = (
            f"{explanations[likely_pattern]}\n\n"
            f"Symptoms that matched this pattern: {matched_reasons}.\n\n"
            "Important: this is educational symptom matching only. "
            "It is not a medical diagnosis and it does not override the model result."
        )

        return likely_pattern, explanation

    # -----------------------------
    # Risk recommendation
    # -----------------------------
    def generate_recommendation(suspicious_prob, nevus_like_prob, checklist_items):
        warning_count = len(checklist_items)

        if suspicious_prob >= 0.60:
            return (
                "High priority: The model detected a high suspicious / non-nevus-like probability. "
                "Dermatologist review is strongly recommended."
            )

        if 0.40 <= suspicious_prob < 0.60:
            return (
                "Uncertain result: The model prediction is close to the decision boundary. "
                "This should not be treated as clearly low-risk or clearly suspicious. "
                "Professional dermatologist review is recommended, especially if warning signs are present."
            )

        if nevus_like_prob > 0.50:
            if warning_count >= 3:
                return (
                    "The model detected more than 50% nevus-like / low-risk probability. "
                    "However, multiple warning signs were selected, so monitoring and dermatologist review are still recommended."
                )

            return (
                "The model detected more than 50% nevus-like / low-risk probability. "
                "Continue monitoring the lesion and seek medical advice if it changes, bleeds, itches, becomes painful, or grows."
            )

        return (
            "The result is not strongly confident. If the lesion has concerning symptoms, dermatologist review is recommended."
        )

    # -----------------------------
    # Consent image saving
    # -----------------------------
    def save_consented_image(
        uploaded_image,
        suspicious_prob,
        nevus_like_prob,
        final_result,
        checklist_items,
        likely_pattern,
        consent_to_store
    ):
        if not consent_to_store:
            return "Image was not stored because consent was not selected."

        save_dir = "/collected_images/unlabeled"
        os.makedirs(save_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        image_filename = f"consented_image_{timestamp}.png"
        image_path = os.path.join(save_dir, image_filename)

        uploaded_image.save(image_path)

        metadata_path = "/collected_images/metadata.csv"
        file_exists = os.path.exists(metadata_path)

        with open(metadata_path, mode="a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)

            if not file_exists:
                writer.writerow([
                    "timestamp",
                    "image_filename",
                    "image_path",
                    "suspicious_non_nevus_probability",
                    "nevus_like_probability",
                    "final_screening_result",
                    "selected_symptoms",
                    "symptom_based_pattern",
                    "label_status"
                ])

            writer.writerow([
                timestamp,
                image_filename,
                image_path,
                suspicious_prob,
                nevus_like_prob,
                final_result,
                " | ".join(checklist_items),
                likely_pattern,
                "unlabeled_needs_expert_review"
            ])

        collected_images_volume.commit()

        return (
            f"Image was saved successfully in Modal Volume at: {image_path}. "
            "It was stored anonymously as unlabeled data for future model improvement. "
            "It will not be used for training until it is manually reviewed and labeled."
        )

    # -----------------------------
    # PDF report
    # -----------------------------
    def create_pdf_report(
        uploaded_image,
        suspicious_prob,
        nevus_like_prob,
        final_result,
        risk_level,
        checklist_items,
        likely_pattern,
        type_education,
        recommendation,
        saved_image_note,
    ):
        temp_dir = tempfile.gettempdir()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        image_path = os.path.join(temp_dir, f"skin_image_{timestamp}.png")
        pdf_path = os.path.join(temp_dir, f"skin_screening_report_{timestamp}.pdf")

        uploaded_image.save(image_path)

        doc = SimpleDocTemplate(pdf_path, pagesize=A4)
        styles = getSampleStyleSheet()
        story = []

        story.append(Paragraph("AI Skin Screening Report", styles["Title"]))
        story.append(Spacer(1, 12))

        story.append(Paragraph(
            f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            styles["Normal"]
        ))
        story.append(Spacer(1, 12))

        story.append(Paragraph("Uploaded Image", styles["Heading2"]))
        story.append(ReportLabImage(image_path, width=180, height=180))
        story.append(Spacer(1, 12))

        prediction_data = [
            ["Metric", "Result"],
            ["Suspicious / non-nevus-like probability", str(suspicious_prob)],
            ["Nevus-like / low-risk probability", str(nevus_like_prob)],
            ["Final screening result", final_result],
            ["Risk level", risk_level],
            ["Symptom-based status", likely_pattern],
        ]

        table = Table(prediction_data)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ("GRID", (0, 0), (-1, -1), 1, colors.black),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("PADDING", (0, 0), (-1, -1), 8),
        ]))

        story.append(Paragraph("Prediction Summary", styles["Heading2"]))
        story.append(table)
        story.append(Spacer(1, 12))

        story.append(Paragraph("Selected Symptoms / Warning Signs", styles["Heading2"]))

        if checklist_items:
            for item in checklist_items:
                story.append(Paragraph(f"- {item}", styles["Normal"]))
        else:
            story.append(Paragraph("No warning signs were selected.", styles["Normal"]))

        story.append(Spacer(1, 12))

        story.append(Paragraph("Symptom-Based Educational Pattern", styles["Heading2"]))
        story.append(Paragraph(f"Status: {likely_pattern}", styles["Normal"]))
        story.append(Paragraph(type_education.replace("\n", "<br/>"), styles["Normal"]))
        story.append(Spacer(1, 12))

        story.append(Paragraph("Recommended Next Step", styles["Heading2"]))
        story.append(Paragraph(recommendation, styles["Normal"]))
        story.append(Spacer(1, 12))

        story.append(Paragraph("Data Consent / Future Improvement", styles["Heading2"]))
        story.append(Paragraph(saved_image_note, styles["Normal"]))
        story.append(Spacer(1, 12))

        story.append(Paragraph("Important Disclaimer", styles["Heading2"]))
        story.append(Paragraph(
            "This tool is for educational and screening-support purposes only. "
            "It is not a medical diagnosis and should not replace a dermatologist or professional medical examination. "
            "The current model should be interpreted as nevus-like/low-risk vs suspicious/non-nevus-like screening, not as a final cancer diagnosis.",
            styles["Normal"]
        ))

        doc.build(story)

        return pdf_path

    # -----------------------------
    # Main prediction function
    # -----------------------------
    def predict(img, checklist_items, consent_to_store):
        if img is None:
            return (
                {"No image uploaded": 1.0},
                "Please upload an image first.",
                None
            )

        if checklist_items is None:
            checklist_items = []

        uploaded_image = Image.fromarray(np.array(img)).convert("RGB")
        tensor = val_test_transforms(uploaded_image).unsqueeze(0).to(device)

        with torch.no_grad():
            prob = model(tensor).squeeze().item()

        suspicious_prob = round(prob, 4)
        nevus_like_prob = round(1 - prob, 4)

        if suspicious_prob >= 0.60:
            final_result = "Suspicious / High Priority"
            risk_level = "High Risk"
        elif suspicious_prob >= 0.40:
            final_result = "Uncertain / Needs Review"
            risk_level = "Uncertain"
        else:
            final_result = "Nevus-like / Low Risk"
            risk_level = "Low Risk"

        # Important rule:
        # If model is more than 50% nevus-like / low-risk, do NOT show malignant-type matching.
        if nevus_like_prob > 0.50:
            likely_pattern = "Nevus-like probability is above 50%"
            type_education = (
                "The model detected more than 50% nevus-like / low-risk probability. "
                "Because of this, the app does not display malignant-type educational matching, even if symptoms were selected. "
                "The selected symptoms are still shown as warning signs, but this section avoids suggesting a malignant type when the model prediction is mostly low-risk. "
                "If the lesion is changing, bleeding, painful, itchy, or clinically concerning, dermatologist review is still recommended."
            )
        else:
            likely_pattern, type_education = symptom_type_education(checklist_items)

        recommendation = generate_recommendation(
            suspicious_prob,
            nevus_like_prob,
            checklist_items
        )

        saved_image_note = save_consented_image(
            uploaded_image=uploaded_image,
            suspicious_prob=suspicious_prob,
            nevus_like_prob=nevus_like_prob,
            final_result=final_result,
            checklist_items=checklist_items,
            likely_pattern=likely_pattern,
            consent_to_store=consent_to_store,
        )

        selected_warnings = ", ".join(checklist_items) if checklist_items else "None selected"

        report_text = f"""
# AI Skin Screening Report

## 1. Prediction Summary
- **Suspicious / non-nevus-like probability:** {suspicious_prob}
- **Nevus-like / low-risk probability:** {nevus_like_prob}
- **Final screening result:** {final_result}
- **Risk level:** {risk_level}

## 2. Doctor Mode: Selected Symptoms / Warning Signs
**{selected_warnings}**

## 3. Symptom-Based Educational Pattern
- **Status:** {likely_pattern}

{type_education}

## 4. What This Model Means
This deployed model is used as a **screening support model**.

It should be interpreted as:

- **Nevus-like / low-risk:** the image looks more similar to nevus-like examples learned during training.
- **Suspicious / non-nevus-like:** the image looks more similar to suspicious or non-nevus-like examples learned during training.
- **Uncertain / Needs Review:** the probability is close to the decision boundary, so the app avoids giving a confident label.

## 5. Recommended Next Step
{recommendation}

## 6. Data Consent / Future Improvement
{saved_image_note}

## 7. Important Disclaimer
This tool is for educational and screening-support purposes only. It is **not a medical diagnosis**.

The model should not replace dermatologist examination. If the result is uncertain or symptoms are concerning, professional review is recommended.
"""

        pdf_path = create_pdf_report(
            uploaded_image=uploaded_image,
            suspicious_prob=suspicious_prob,
            nevus_like_prob=nevus_like_prob,
            final_result=final_result,
            risk_level=risk_level,
            checklist_items=checklist_items,
            likely_pattern=likely_pattern,
            type_education=type_education,
            recommendation=recommendation,
            saved_image_note=saved_image_note,
        )

        return (
            {
                "Suspicious / non-nevus-like": suspicious_prob,
                "Nevus-like / low-risk": nevus_like_prob
            },
            report_text,
            pdf_path
        )

    demo = gr.Interface(
        fn=predict,
        inputs=[
            gr.Image(
                type="numpy",
                label="Upload skin lesion image"
            ),
            gr.CheckboxGroup(
                choices=[
                    "Asymmetry",
                    "Irregular border",
                    "Multiple colors",
                    "Diameter larger than 6 mm",
                    "Changing size, shape, or color",
                    "New or rapidly changing mole",
                    "Dark black or very dark lesion",

                    "Shiny or pearly bump",
                    "Pink or reddish growth",
                    "Visible tiny blood vessels",
                    "Scar-like white or waxy area",

                    "Rough or scaly patch",
                    "Wart-like growth",
                    "Firm red bump",
                    "Tender or painful lesion",

                    "Purple, red, or brown spots",
                    "Dark patches or plaques",
                    "Painless skin lesions",
                    "Swelling around the lesion",
                    "Lesions inside the mouth",
                    "Multiple lesions in different areas",

                    "Persistent rash-like lesion",
                    "Red or purple patches",
                    "Scaly itchy patches",
                    "Raised plaques",
                    "Lesion in areas not exposed to sun",
                    "Swollen lymph nodes",

                    "Fast-growing painless bump",
                    "Firm red, pink, or purple nodule",
                    "New rapidly growing lesion",

                    "Dry crusty spot",
                    "Lesion on sun-exposed area",

                    "Open sore that does not heal",
                    "Bleeding",
                    "Crusting",
                    "Itching or pain"
                ],
                label="Doctor Mode: Select visible or known symptoms/warning signs",
            ),
            gr.Checkbox(
                label="I agree to allow this image to be stored anonymously for future model improvement after expert review.",
                value=False
            )
        ],
        outputs=[
            gr.Label(
                num_top_classes=2,
                label="Screening Prediction"
            ),
            gr.Markdown(
                label="AI Screening Report"
            ),
            gr.File(
                label="Download PDF Report"
            )
        ],
        title="Skin Lesion Screening Support Tool",
        description=(
            "Upload a skin lesion image. The system gives a screening-support result: "
            "nevus-like / low-risk, suspicious / non-nevus-like, or uncertain / needs review. "
            "It also includes Doctor Mode, an educational report, PDF download, and consent-based image collection. "
            "Educational use only, not a medical diagnosis."
        ),
        flagging_mode="never"
    )

    fastapi_app = FastAPI()
    fastapi_app = gr.mount_gradio_app(
        fastapi_app,
        demo,
        path="/"
    )

    return fastapi_app