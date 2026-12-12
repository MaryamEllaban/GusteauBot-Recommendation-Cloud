from pathlib import Path
import csv, json
from datetime import date

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image, PageBreak, KeepTogether
)
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT = ROOT / "deliverables"
OUT.mkdir(exist_ok=True)

def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def read_text(path):
    p = ROOT / path
    return p.read_text(encoding="utf-8") if p.exists() else "Not available."

def fmt(x, digits=4):
    try:
        return f"{float(x):.{digits}f}"
    except (ValueError, TypeError):
        return str(x or "N/A")

config = json.loads((REPORTS / "experiment_config.json").read_text())
final_rows = read_csv(REPORTS / "final_evaluation/final_model_comparison.csv")
rating_rows = read_csv(REPORTS / "rating_prediction_models_comparison.csv")
content_rows = read_csv(REPORTS / "content_based_results_summary.csv")
demographic = read_text("reports/demographic/demographic_significance_summary.txt")

hybrid = next((r for r in final_rows if r["model"] == "Hybrid H2"), {})
popularity = next((r for r in final_rows if r["model"] == "Popularity"), {})
knowledge = next((r for r in final_rows if r["model"] == "Knowledge-Based"), {})

item_cf = config["hybrid_weights"]["item_cf_weight"]
mf = config["hybrid_weights"]["mf_weight"]
kb = config["hybrid_weights"]["kb_weight"]
cat_w = config["knowledge_weights"]["category_weight"]
budget_w = config["knowledge_weights"]["budget_weight"]

# ---------------- PDF ----------------
pdf_path = OUT / "GusteauBot_Final_Project_Report.pdf"
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(
    name="CoverTitle", parent=styles["Title"], fontSize=25,
    leading=32, alignment=TA_CENTER, textColor=colors.HexColor("#17365D"),
    spaceAfter=18
))
styles.add(ParagraphStyle(
    name="Section", parent=styles["Heading1"], fontSize=16,
    leading=20, textColor=colors.HexColor("#17365D"),
    spaceBefore=12, spaceAfter=8
))
styles.add(ParagraphStyle(
    name="SubSection", parent=styles["Heading2"], fontSize=12,
    leading=15, textColor=colors.HexColor("#24527A"),
    spaceBefore=8, spaceAfter=5
))
styles.add(ParagraphStyle(
    name="BodyCustom", parent=styles["BodyText"], fontSize=9,
    leading=13, alignment=TA_LEFT, spaceAfter=7
))
styles.add(ParagraphStyle(
    name="SmallCustom", parent=styles["BodyText"], fontSize=8,
    leading=10, spaceAfter=4
))

def P(text, style="BodyCustom"):
    return Paragraph(text, styles[style])

def pdf_table(data, widths=None):
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE", (0,0), (-1,-1), 8),
        ("GRID", (0,0), (-1,-1), 0.4, colors.HexColor("#B7C9D6")),
        ("ROWBACKGROUNDS", (0,1), (-1,-1),
         [colors.white, colors.HexColor("#EEF3F8")]),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("LEFTPADDING", (0,0), (-1,-1), 6),
        ("RIGHTPADDING", (0,0), (-1,-1), 6),
        ("TOPPADDING", (0,0), (-1,-1), 6),
        ("BOTTOMPADDING", (0,0), (-1,-1), 6),
    ]))
    return t

story = []
story += [
    Spacer(1, 2.0*cm),
    P("GusteauBot", "CoverTitle"),
    P("Hybrid Restaurant Recommendation System", "CoverTitle"),
    Spacer(1, 0.4*cm),
    P("Final Graduation / Course Project Report", "Heading2"),
    Spacer(1, 1.0*cm),
    P("<b>University:</b> [University name]"),
    P("<b>Faculty / Department:</b> [Faculty and department]"),
    P("<b>Prepared by:</b> [Insert the names of the eight team members]"),
    P("<b>Supervisor:</b> [Supervisor name]"),
    P("<b>Teaching Assistant:</b> [TA name]"),
    P("<b>Submission date:</b> " + date.today().isoformat()),
    Spacer(1, 1.2*cm),
    P("University and faculty logos can be inserted in this cover page."),
    PageBreak()
]

sections = [
("Abstract",
"""GusteauBot is a containerized restaurant-menu recommendation web application.
It allows users to create accounts, browse menu items, record ratings, save
preferences, and receive personalized recommendations. The project combines
knowledge-based scoring with item-based collaborative filtering and matrix
factorization in a weighted hybrid model. Separate offline experiments evaluate
content-based and demographic approaches alongside baseline recommenders.
The application uses a React frontend, FastAPI backend, and PostgreSQL database,
with Docker Compose for deployment."""),
("1. Introduction",
"""Online restaurant menus can contain many dishes, making it difficult for
customers to identify options that match their interests and budgets.
Recommendation systems can reduce this search effort by using item information,
user preferences, and feedback from previous users. GusteauBot applies a hybrid
recommendation approach to a restaurant menu and provides a web interface for
user interaction."""),
("2. Problem Statement",
"""The system addresses the problem of presenting relevant restaurant dishes
to users when menu catalogs contain multiple categories and prices, and when
users have different histories and preferences. It must also handle limited
feedback, including new users and items with few or no ratings."""),
("3. Objectives",
"""The project objectives are to provide user registration and authentication;
display restaurant menu items; allow users to submit ratings; store user
preferences; generate personalized top-N recommendations; compare multiple
recommendation approaches; and deploy the application as containerized services."""),
("4. System Requirements and Technology",
"""The application is implemented with React and Vite for the frontend,
FastAPI for the backend API, PostgreSQL for persistent storage, and Docker
Compose for multi-service deployment. The backend exposes API endpoints for
authentication, menu access, preferences, ratings, and recommendations.
The frontend communicates with the backend through the Nginx reverse proxy."""),
("5. System Architecture",
"""The system follows a three-tier architecture. The presentation tier is the
React web client. The application tier is the FastAPI service, which handles
authentication, business logic, and recommendation generation. The data tier
is PostgreSQL, which stores users, menu items, preferences, ratings, and
interaction records. Docker Compose coordinates the database, backend, and
frontend containers."""),
("6. Recommendation Algorithms",
"""The project investigates several recommendation approaches. Popularity and
global/item averages provide baselines. Item-based collaborative filtering
uses similarities between items derived from user ratings. Matrix factorization
learns latent user and item representations using FunkSVD. Content-based
filtering represents menu text using TF-IDF features and item cosine similarity.
Demographic evaluation estimates ratings from demographic-group statistics.
Knowledge-based recommendation scores menu items using user category and
budget preferences."""),
("7. Hybrid Recommendation Model",
f"""The selected live hybrid model is H2, combining Item-Based Collaborative
Filtering, Matrix Factorization, and Knowledge-Based scoring. The selected
weights are Item-CF = {item_cf:.2f}, Matrix Factorization = {mf:.2f}, and
Knowledge-Based = {kb:.2f}. The knowledge-based component uses category weight
{cat_w:.2f} and budget weight {budget_w:.2f}. Component scores are combined
using weighted ranking scores in the live recommendation service. The model
identifier returned by the API is H2_ItemCF_MF_KB."""),
("8. Cold-Start Considerations",
"""For users with no rating history, collaborative components have limited
personalization information and the knowledge-based component can provide
recommendations from available preferences. For items without sufficient
rating history, collaborative predictions may fall back to a global estimate;
menu metadata can still make the item eligible for knowledge-based or
content-based consideration. These fallback behaviors should be described
separately from claims of fully personalized cold-start performance."""),
("9. Experimental Methodology",
"""Offline experiments use five-fold train/test splits. Model evaluation
includes rating-prediction metrics (MAE and RMSE) and top-N ranking metrics
(Precision@3, Recall@3, and NDCG@3). These metric families measure different
tasks and should not be compared directly. Hybrid weight selection and
knowledge-weight selection were performed using separate validation results.
The final ranking comparison reports 500 evaluations per listed model."""),
("10. Experimental Results",
""),
("11. Demographic Analysis",
"""The demographic significance analysis tested 131 menu items using the
Kruskal-Wallis test, with at least 20 ratings per age group and Benjamini-Hochberg
correction for multiple comparisons. No item remained statistically significant
after correction. Therefore, the current live hybrid does not include a
demographic scoring component. This result does not prove demographic
information can never help; it indicates that this analysis did not establish
a reliable effect in the tested data."""),
("12. Implementation and Deployment",
"""The application is deployed using Docker Compose with separate PostgreSQL,
FastAPI backend, and frontend services. The frontend is exposed on host port
8081. The backend is available internally to the Compose network and is
accessed by the frontend through Nginx. The database is exposed locally on
port 5433. Persistent Docker volumes are used for database storage."""),
("13. Current Scope and Limitations",
"""The live recommendation engine currently combines Item-CF, Matrix
Factorization, and Knowledge-Based scoring. Content-Based and demographic
approaches are represented by offline evaluation experiments, not active
components of the live hybrid. Dietary preferences are stored by the
application, but structured verified ingredient/allergen metadata is not
currently available to guarantee dietary filtering in recommendation scores.
The demographic evaluation found no corrected significant item-level effects.
Offline operation and clean-machine restoration must be verified separately
before claiming a fully offline distributable package."""),
("14. Conclusion and Future Work",
"""GusteauBot demonstrates an end-to-end containerized restaurant recommendation
application with persistent user data, ratings, preferences, and a hybrid
recommendation engine. The selected H2 model combines collaborative and
knowledge-based signals. Future work includes verified structured dietary
metadata, further cold-start evaluation, improved content features, and
automated deployment and offline packaging tests."""),
("References and Reproducibility",
"""Implementation and experiment artifacts are maintained in the project
source tree. Key reproducibility artifacts include reports/experiment_config.json,
the five-fold evaluation reports, the final evaluation CSV files, and scripts
under scripts/. The final submission should include the exact software versions,
dataset provenance, and any institution-required citation style.""")
]

for heading, body in sections:
    story.append(P(heading, "Section"))
    if body:
        story.append(P(body))

story.append(P("Top-N ranking comparison", "SubSection"))
table = [["Model", "Precision@3", "Recall@3", "NDCG@3", "Evaluations"]]
for r in final_rows:
    table.append([r["model"], fmt(r["precision_at_3"]), fmt(r["recall_at_3"]),
                  fmt(r["ndcg_at_3"]), r["evaluations"]])
story.append(pdf_table(table, [4.5*cm, 2.5*cm, 2.5*cm, 2.5*cm, 2.5*cm]))
story.append(Spacer(1, 10))

story.append(P("Rating-prediction comparison", "SubSection"))
table = [["Model", "MAE", "RMSE", "Test ratings"]]
for r in rating_rows:
    table.append([r["model"], fmt(r["mae"]), fmt(r["rmse"]), r["test_ratings"]])
story.append(pdf_table(table, [7*cm, 3*cm, 3*cm, 3*cm]))
story.append(Spacer(1, 10))

story.append(P("Content-based evaluation", "SubSection"))
if len(content_rows) >= 2:
    story.append(P(
        f"Mean MAE: {fmt(content_rows[0].get('mae'))}; "
        f"Mean RMSE: {fmt(content_rows[0].get('rmse'))}; "
        f"Test ratings: 2,283; fallback predictions: 155."
    ))

story.append(P("Demographic analysis summary", "SubSection"))
story.append(P(demographic.replace("\n", "<br/>")))

for filename, caption in [
    ("rating_distribution.png", "Rating distribution"),
    ("item_popularity_distribution.png", "Item popularity distribution"),
    ("user_activity_distribution.png", "User activity distribution"),
    ("user_item_matrix_heatmap.png", "User-item rating matrix heatmap"),
]:
    path = REPORTS / "figures" / filename
    if path.exists():
        story.append(PageBreak())
        story.append(P(caption, "SubSection"))
        story.append(Image(str(path), width=16*cm, height=9*cm))

def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(2*cm, 1.2*cm, "GusteauBot - Final Project Report")
    canvas.drawRightString(19*cm, 1.2*cm, f"Page {doc.page}")
    canvas.restoreState()

doc = SimpleDocTemplate(
    str(pdf_path), pagesize=A4,
    rightMargin=2*cm, leftMargin=2*cm,
    topMargin=1.8*cm, bottomMargin=2*cm
)
doc.build(story, onFirstPage=footer, onLaterPages=footer)

# ---------------- Editable DOCX ----------------
word_path = OUT / "GusteauBot_Final_Project_Report.docx"
wd = Document()
sec = wd.sections[0]
sec.top_margin = Inches(0.7)
sec.bottom_margin = Inches(0.7)
sec.left_margin = Inches(0.8)
sec.right_margin = Inches(0.8)

p = wd.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run("GusteauBot\n")
run.bold = True
run.font.size = Pt(28)
run.font.color.rgb = RGBColor(23, 54, 93)
run2 = p.add_run("Hybrid Restaurant Recommendation System")
run2.font.size = Pt(17)
run2.bold = True

for line in [
    "Final Graduation / Course Project Report",
    "University: [University name]",
    "Faculty / Department: [Faculty and department]",
    "Prepared by: [Insert the names of the eight team members]",
    "Supervisor: [Supervisor name]",
    "Teaching Assistant: [TA name]",
    f"Submission date: {date.today().isoformat()}",
    "University and faculty logos can be inserted on this cover page."
]:
    q = wd.add_paragraph(line)
    q.alignment = WD_ALIGN_PARAGRAPH.CENTER

wd.add_page_break()
for heading, body in sections:
    wd.add_heading(heading, level=1)
    if body:
        wd.add_paragraph(body)

wd.add_heading("Top-N ranking comparison", level=2)
t = wd.add_table(rows=1, cols=5)
t.alignment = WD_TABLE_ALIGNMENT.CENTER
for c, value in zip(t.rows[0].cells,
                    ["Model", "Precision@3", "Recall@3", "NDCG@3", "Evaluations"]):
    c.text = value
for r in final_rows:
    cells = t.add_row().cells
    vals = [r["model"], fmt(r["precision_at_3"]), fmt(r["recall_at_3"]),
            fmt(r["ndcg_at_3"]), r["evaluations"]]
    for c, value in zip(cells, vals):
        c.text = value

wd.add_heading("Rating-prediction comparison", level=2)
t = wd.add_table(rows=1, cols=4)
for c, value in zip(t.rows[0].cells, ["Model", "MAE", "RMSE", "Test ratings"]):
    c.text = value
for r in rating_rows:
    cells = t.add_row().cells
    for c, value in zip(cells, [r["model"], fmt(r["mae"]),
                                fmt(r["rmse"]), r["test_ratings"]]):
        c.text = value

wd.add_heading("Demographic analysis summary", level=2)
wd.add_paragraph(demographic)

for filename, caption in [
    ("rating_distribution.png", "Rating distribution"),
    ("item_popularity_distribution.png", "Item popularity distribution"),
    ("user_activity_distribution.png", "User activity distribution"),
    ("user_item_matrix_heatmap.png", "User-item rating matrix heatmap"),
]:
    path = REPORTS / "figures" / filename
    if path.exists():
        wd.add_heading(caption, level=2)
        wd.add_picture(str(path), width=Inches(5.8))

wd.save(word_path)

print("REPORTS CREATED:")
print(pdf_path)
print(word_path)
print("PDF bytes:", pdf_path.stat().st_size)
print("DOCX bytes:", word_path.stat().st_size)
