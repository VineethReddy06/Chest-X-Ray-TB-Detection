import os
import datetime
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from io import BytesIO
from PIL import Image as PILImage
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.colors import HexColor, black, red, darkblue
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image, PageBreak, KeepTogether
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY, TA_RIGHT
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def save_confusion_matrix(cm: np.ndarray, output_path: str, classes: Tuple[str, str] = ("Normal", "TB")) -> None:
    """Save a confusion matrix figure to disk without opening a GUI window."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    plt.figure(figsize=(5, 5))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()

    plt.xticks(np.arange(len(classes)), classes)
    plt.yticks(np.arange(len(classes)), classes)

    for i in range(len(classes)):
        for j in range(len(classes)):
            plt.text(j, i, int(cm[i, j]), ha="center", va="center", color="black")

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def build_patient_report_pdf(
    pdf_path: str,
    image_path: str,
    gradcam_path: str,
    prediction: str,
    confidence: float,
    model_metrics: Dict[str, float],
    cm_image_path: str,
) -> None:
    """Generate professional hospital-style medical report PDF using ReportLab (fast)."""
    os.makedirs(os.path.dirname(pdf_path), exist_ok=True)

    # Create PDF document
    doc = SimpleDocTemplate(pdf_path, pagesize=letter, topMargin=0.5*inch, bottomMargin=0.5*inch)
    story = []
    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=16,
        textColor=darkblue,
        spaceAfter=6,
        alignment=TA_CENTER,
        fontName='Helvetica-Bold'
    )

    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=12,
        textColor=darkblue,
        spaceAfter=8,
        spaceBefore=8,
        fontName='Helvetica-Bold'
    )

    body_style = ParagraphStyle(
        'CustomBody',
        parent=styles['BodyText'],
        fontSize=10,
        spaceAfter=6,
        alignment=TA_JUSTIFY
    )

    # PAGE 1: CLINICAL REPORT
    now = datetime.datetime.now()
    report_id = f"CXR-{now.strftime('%Y%m%d%H%M%S')}"
    report_date = now.strftime("%d-%b-%Y %H:%M:%S")

    # Hospital Header
    header_data = [
        ["MEDICAL IMAGING DIAGNOSTICS CENTER"],
        ["Chest X-Ray Automated Analysis Report"],
    ]
    header_table = Table(header_data, colWidths=[7*inch])
    header_table.setStyle(TableStyle([
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('FONTNAME', (0, 0), (0, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (0, 0), 14),
        ('FONTNAME', (0, 1), (0, 1), 'Helvetica-Oblique'),
        ('FONTSIZE', (0, 1), (0, 1), 11),
    ]))
    story.append(header_table)
    story.append(Spacer(1, 0.15*inch))

    # Report Info
    info_data = [
        ['REPORT ID:', report_id],
        ['Date of Report:', report_date],
        ['Exam Type:', 'Chest X-Ray (CXR)'],
        ['Analysis Method:', 'Deep Learning (DenseNet-121)'],
    ]
    info_table = Table(info_data, colWidths=[1.5*inch, 4.5*inch])
    info_table.setStyle(TableStyle([
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(info_table)
    story.append(Spacer(1, 0.2*inch))

    # Clinical Findings
    story.append(Paragraph("CLINICAL FINDINGS:", heading_style))
    prediction_text = "No evidence of tuberculosis detected" if prediction == "Normal" else "Evidence of tuberculosis detected"
    confidence_level = "HIGH" if confidence >= 90 else "MODERATE" if confidence >= 70 else "LOW"
    
    findings = f"<b>Primary Finding:</b> {prediction_text}<br/><b>Confidence Level:</b> {confidence:.2f}% ({confidence_level})"
    story.append(Paragraph(findings, body_style))
    story.append(Spacer(1, 0.15*inch))

    # Impression
    story.append(Paragraph("IMPRESSION:", heading_style))
    if prediction == "TB":
        impression_text = (
            "Based on automated AI analysis of the chest radiograph, findings are consistent "
            "with possible tuberculosis. Further clinical correlation and confirmation by "
            "qualified radiologist is strongly recommended. Consider additional imaging "
            "and clinical investigation as clinically indicated."
        )
    else:
        impression_text = (
            "No radiographic evidence of active tuberculosis is evident on this examination. "
            "The chest appears radiographically normal. Clinical correlation with patient "
            "presentation is recommended."
        )
    story.append(Paragraph(impression_text, body_style))
    story.append(Spacer(1, 0.15*inch))

    # Recommendations
    story.append(Paragraph("RECOMMENDATION:", heading_style))
    if prediction == "TB":
        rec_text = (
            "• Refer to pulmonologist for clinical evaluation<br/>"
            "• Consider TB screening (Mantoux test/IGRA)<br/>"
            "• Further imaging as clinically indicated<br/>"
            "• Patient isolation precautions if confirmed"
        )
    else:
        rec_text = (
            "• Routine follow-up as clinically indicated<br/>"
            "• Continue standard preventive measures<br/>"
            "• Report if symptoms develop"
        )
    story.append(Paragraph(rec_text, body_style))
    story.append(Spacer(1, 0.15*inch))

    # Disclaimer
    disclaimer_style = ParagraphStyle(
        'Disclaimer',
        parent=styles['BodyText'],
        fontSize=8,
        textColor=red,
        spaceAfter=6,
        alignment=TA_CENTER,
        fontName='Helvetica-Oblique'
    )
    disclaimer = (
        "This report is generated using an AI-based analysis system trained on chest X-ray datasets. "
        "This analysis is intended as a supplementary tool and NOT a substitute for "
        "professional medical diagnosis. All results must be reviewed by a qualified physician."
    )
    story.append(Paragraph(disclaimer, disclaimer_style))

    # PAGE BREAK
    story.append(PageBreak())

    # PAGE 2: IMAGES
    story.append(Paragraph("RADIOGRAPHIC IMAGES", heading_style))
    story.append(Spacer(1, 0.1*inch))

    # Add original X-ray if exists
    if os.path.exists(image_path):
        story.append(Paragraph("Original Chest X-Ray Image", body_style))
        try:
            img = Image(image_path, width=3.5*inch, height=2.8*inch)
            story.append(img)
            story.append(Spacer(1, 0.15*inch))
        except:
            pass

    # Add Grad-CAM if exists
    if os.path.exists(gradcam_path):
        story.append(Paragraph("AI Attention Map (Grad-CAM) - Areas of Focus for Classification", body_style))
        try:
            cam_img = Image(gradcam_path, width=3.5*inch, height=2.8*inch)
            story.append(cam_img)
        except:
            pass

    # PAGE BREAK
    story.append(PageBreak())

    # PAGE 3: METRICS & VALIDATION
    story.append(Paragraph("MODEL VALIDATION METRICS", heading_style))
    story.append(Spacer(1, 0.1*inch))

    # Metrics table
    metrics_data = [
        ['Metric', 'Value', 'Interpretation'],
        ['Overall Accuracy', f"{model_metrics.get('accuracy', 0.0) * 100:.2f}%", 'Correct predictions overall'],
        ['Sensitivity (Recall TB)', f"{model_metrics.get('recall_tb', 0.0) * 100:.2f}%", 'True TB detection rate'],
        ['Specificity', f"{model_metrics.get('specificity_normal', 0.0) * 100:.2f}%", 'True negative rate'],
        ['Precision (TB)', f"{model_metrics.get('precision_tb', 0.0) * 100:.2f}%", 'TB prediction accuracy'],
        ['F1-Score', f"{model_metrics.get('f1_tb', 0.0) * 100:.2f}%", 'Balanced precision/recall'],
    ]

    metrics_table = Table(metrics_data, colWidths=[2*inch, 1.5*inch, 2.5*inch])
    metrics_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), HexColor('#003366')),
        ('TEXTCOLOR', (0, 0), (-1, 0), '#FFFFFF'),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
        ('GRID', (0, 0), (-1, -1), 1, black),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), ['#F0F0F0', '#FFFFFF']),
    ]))
    story.append(metrics_table)
    story.append(Spacer(1, 0.2*inch))

    # Confusion matrix
    story.append(Paragraph("Confusion Matrix Visualization:", body_style))
    if os.path.exists(cm_image_path):
        try:
            cm_img = Image(cm_image_path, width=3*inch, height=2.4*inch)
            story.append(cm_img)
        except:
            pass

    story.append(Spacer(1, 0.3*inch))

    # Footer
    footer_style = ParagraphStyle(
        'Footer',
        parent=styles['BodyText'],
        fontSize=8,
        textColor=HexColor('#666666'),
        alignment=TA_CENTER,
        fontName='Helvetica-Oblique'
    )
    footer = f"Report Generated: {now.strftime('%Y-%m-%d %H:%M:%S')} | For Clinical Use Only - AI-Assisted Diagnosis"
    story.append(Paragraph(footer, footer_style))

    # Build PDF
    doc.build(story)


def evaluate_model(
    dataset_dir: str = "final_dataset",
    model_path: str = "tb_app/tb_densenet_final.pth",
    batch_size: int = 16,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Run offline evaluation and return summary metrics and confusion matrix."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    dataset = datasets.ImageFolder(dataset_dir, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    model = models.densenet121(pretrained=False)
    model.classifier = nn.Linear(model.classifier.in_features, 2)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            y_true.extend(labels.numpy())
            y_pred.extend(preds.cpu().numpy())

    report = classification_report(
        y_true,
        y_pred,
        target_names=["Normal", "TB"],
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred)

    tn, fp, fn, tp = cm.ravel()
    metrics = {
        "accuracy": report.get("accuracy", 0.0),
        "precision_tb": report.get("TB", {}).get("precision", 0.0),
        "recall_tb": report.get("TB", {}).get("recall", 0.0),
        "f1_tb": report.get("TB", {}).get("f1-score", 0.0),
        "specificity_normal": tn / (tn + fp) if (tn + fp) else 0.0,
    }

    return metrics, cm


if __name__ == "__main__":
    metrics, cm = evaluate_model()
    print("Offline evaluation metrics:")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")

    save_confusion_matrix(cm, "confusion_matrix.png")
    print("Saved confusion matrix to confusion_matrix.png")
