"""Create a more detailed, presentation-readable version: baocao1.pptx."""

from pathlib import Path
from types import SimpleNamespace

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "baocao1.pptx"


def rect(slide, x, y, w, h, color, radius=False, line=None):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid(); shape.fill.fore_color.rgb = color
    shape.line.color.rgb = line or color
    return shape


def textbox(slide, text, x, y, w, h, size=18, color=None, bold=False,
            align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame; tf.clear(); tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.06)
    tf.margin_top = tf.margin_bottom = Inches(0.06)
    tf.vertical_anchor = valign
    para = tf.paragraphs[0]; para.alignment = align
    run = para.add_run(); run.text = text
    run.font.name = "Aptos"; run.font.size = Pt(size); run.font.bold = bold
    run.font.color.rgb = color or RGBColor(28, 39, 55)
    return box


def base_slide(title, section=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid(); slide.background.fill.fore_color.rgb = WHITE
    rect(slide, 0, 0, 13.333, 0.12, CYAN)
    if section:
        textbox(slide, section.upper(), 0.65, 0.32, 4.0, 0.3, 10, BLUE, True)
    textbox(slide, title, 0.65, 0.65, 12.0, 0.65, 28, NAVY, True)
    rect(slide, 0.65, 1.32, 0.72, 0.05, CYAN)
    return slide


def footer(slide, number):
    textbox(slide, "FUNCTION APPROXIMATION MLP · BẢN CHI TIẾT", 0.65, 7.12, 5.0, 0.22, 9, MID, True)
    textbox(slide, f"{number:02d}", 12.2, 7.08, 0.48, 0.25, 10, MID, True, align=PP_ALIGN.RIGHT)


def metric_card(slide, x, y, w, label, value, accent, note=None):
    rect(slide, x, y, w, 1.18, LIGHT, True, LIGHT)
    rect(slide, x, y, 0.08, 1.18, accent)
    textbox(slide, label.upper(), x+0.25, y+0.16, w-0.4, 0.25, 10, MID, True)
    textbox(slide, value, x+0.25, y+0.43, w-0.4, 0.45, 21, NAVY, True)
    if note:
        textbox(slide, note, x+0.25, y+0.88, w-0.4, 0.2, 9, MID)


def add_picture_fit(slide, path, x, y, w, h):
    with Image.open(path) as image:
        iw, ih = image.size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    return slide.shapes.add_picture(str(path), Inches(x + (w-pw)/2), Inches(y + (h-ph)/2),
                                    width=Inches(pw), height=Inches(ph))


NAVY = RGBColor(15, 30, 55)
BLUE = RGBColor(27, 105, 174)
CYAN = RGBColor(37, 184, 213)
TEAL = RGBColor(19, 148, 133)
ORANGE = RGBColor(242, 153, 74)
WHITE = RGBColor(255, 255, 255)
LIGHT = RGBColor(243, 247, 251)
MID = RGBColor(102, 116, 135)
DARK = RGBColor(28, 39, 55)
GREEN = RGBColor(31, 157, 109)

prs = Presentation(ROOT / "baocao.pptx")
BASE_COUNT = len(prs.slides)
bp = SimpleNamespace(
    prs=prs, rect=rect, textbox=textbox, base_slide=base_slide, footer=footer,
    metric_card=metric_card, add_picture_fit=add_picture_fit,
    NAVY=NAVY, BLUE=BLUE, CYAN=CYAN, TEAL=TEAL, ORANGE=ORANGE,
    WHITE=WHITE, LIGHT=LIGHT, MID=MID, DARK=DARK, GREEN=GREEN,
)


def section_label(slide, text, x, y, w=5.5):
    bp.textbox(slide, text.upper(), x, y, w, 0.28, 11, bp.BLUE, True)


def reading_box(slide, title, body, x, y, w, h, accent=bp.BLUE):
    bp.rect(slide, x, y, w, h, bp.LIGHT, True, bp.LIGHT)
    bp.rect(slide, x, y, 0.08, h, accent)
    bp.textbox(slide, title, x + 0.25, y + 0.18, w - 0.45, 0.35, 15, bp.NAVY, True)
    bp.textbox(slide, body, x + 0.25, y + 0.66, w - 0.45, h - 0.82, 13, bp.DARK)


# 16 — Detailed data explanation
slide = bp.base_slide("Đọc dữ liệu & tránh data leakage", "Phụ lục trình bày")
reading_box(
    slide,
    "Dữ liệu được tạo như thế nào?",
    "Ta sinh 2.500 cặp (x₁, x₂) trong miền x₁ ∈ [−2, 2], x₂ ∈ [−4, 4]. "
    "Nhãn y không phải nhãn thủ công mà được tính trực tiếp từ công thức Gaussian. "
    "Dữ liệu được xáo trộn với seed 42 để kết quả có thể tái lập.",
    0.7, 1.62, 5.85, 2.05, bp.BLUE,
)
reading_box(
    slide,
    "Vì sao phải chia ba tập?",
    "Train dùng để cập nhật trọng số. Validation dùng để chọn checkpoint có loss thấp nhất "
    "và so sánh cấu hình. Test được khóa lại đến cuối, chỉ dùng một lần để ước lượng khả năng "
    "tổng quát hóa. Nếu dùng test để chọn mô hình, kết quả test sẽ bị lạc quan.",
    6.78, 1.62, 5.85, 2.05, bp.TEAL,
)
bp.metric_card(slide, 0.9, 4.18, 3.35, "Train", "2.000 mẫu", bp.TEAL, "tối ưu tham số")
bp.metric_card(slide, 4.98, 4.18, 3.35, "Validation", "400 mẫu", bp.BLUE, "chọn checkpoint")
bp.metric_card(slide, 9.05, 4.18, 3.35, "Test", "100 mẫu", bp.ORANGE, "đánh giá cuối")
bp.textbox(slide, "Câu nên nói: “Mọi cấu hình dùng cùng dữ liệu và cách chia, vì vậy phép so sánh là công bằng.”",
           1.0, 5.88, 11.3, 0.55, 15, bp.NAVY, True, align=PP_ALIGN.CENTER)
bp.footer(slide, BASE_COUNT + 1)


# 17 — Forward/backprop details
slide = bp.base_slide("MLP học hàm Gaussian như thế nào?", "Phụ lục trình bày")
steps = [
    ("1", "Forward", "Đầu vào đi qua các lớp Linear và Tanh để tạo dự đoán ŷ."),
    ("2", "Loss", "MSE đo bình phương khoảng cách giữa dự đoán ŷ và nhãn thật y."),
    ("3", "Backward", "loss.backward() tính gradient của loss theo từng trọng số."),
    ("4", "Update", "Adam dùng gradient để cập nhật trọng số, làm loss giảm dần."),
]
for i, (number, title, body) in enumerate(steps):
    x = 0.7 + i * 3.12
    bp.rect(slide, x, 1.72, 2.72, 2.18, bp.LIGHT, True, bp.LIGHT)
    bp.textbox(slide, number, x + 0.18, 1.93, 0.42, 0.4, 18, bp.CYAN, True)
    bp.textbox(slide, title, x + 0.18, 2.42, 2.25, 0.35, 17, bp.NAVY, True)
    bp.textbox(slide, body, x + 0.18, 2.88, 2.25, 0.75, 12, bp.DARK)
bp.rect(slide, 0.82, 4.35, 11.7, 1.62, bp.NAVY, True, bp.NAVY)
bp.textbox(slide, "model.train()  →  zero_grad()  →  forward  →  MSE  →  backward()  →  optimizer.step()",
           1.08, 4.68, 11.2, 0.42, 17, bp.WHITE, True, align=PP_ALIGN.CENTER)
bp.textbox(slide, "Validation: model.eval() + torch.no_grad() · Không cập nhật trọng số · Chỉ đo sai số",
           1.08, 5.23, 11.2, 0.34, 13, bp.CYAN, True, align=PP_ALIGN.CENTER)
bp.textbox(slide, "Checkpoint được lưu tại epoch có Validation MSE nhỏ nhất, không phải epoch cuối mặc định.",
           1.0, 6.25, 11.3, 0.38, 14, bp.NAVY, True, align=PP_ALIGN.CENTER)
bp.footer(slide, BASE_COUNT + 2)


# 18 — How to read experiment A
slide = bp.base_slide("Cách đọc thí nghiệm A · Quy mô dữ liệu", "Phụ lục trình bày")
bp.add_picture_fit(slide, ROOT / "results" / "plots" / "A" / "experiment_A_performance.png",
                   0.55, 1.48, 6.7, 4.65)
reading_box(
    slide,
    "Quan sát chính",
    "Khi số mẫu tăng từ 200 lên 2.000, Validation MSE trung bình giảm từ 0,001482 xuống "
    "0,000393, tương đương 73,5%. Độ lệch chuẩn cũng nhìn chung giảm, cho thấy kết quả ổn định hơn.",
    7.5, 1.6, 5.08, 1.72, bp.BLUE,
)
reading_box(
    slide,
    "Diễn giải",
    "Nhiều mẫu giúp mạng quan sát tốt hơn toàn bộ miền đầu vào và giảm phụ thuộc vào một tập mẫu nhỏ. "
    "Train MSE và Validation MSE gần nhau nên chưa có dấu hiệu overfitting rõ.",
    7.5, 3.55, 5.08, 1.62, bp.TEAL,
)
reading_box(
    slide,
    "Giới hạn cần nói",
    "Giữ nguyên 100 epoch đồng nghĩa N lớn có nhiều bước optimizer hơn. Vì vậy đây là tác động kết hợp "
    "của lượng dữ liệu và số lần cập nhật, chưa tách hoàn toàn hai yếu tố.",
    7.5, 5.4, 5.08, 1.2, bp.ORANGE,
)
bp.footer(slide, BASE_COUNT + 3)


# 19 — How to read B and C
slide = bp.base_slide("Cách đọc thí nghiệm B & C", "Phụ lục trình bày")
reading_box(
    slide,
    "B — Độ rộng",
    "1–2 neuron cho cả Train MSE và Validation MSE cao: đây là dấu hiệu underfitting. "
    "Cấu hình 9 neuron đạt Mean Validation MSE thấp nhất, khoảng 0,000374. Cấu hình 10 neuron "
    "cao hơn nhẹ nhưng khoảng cách train–validation vẫn nhỏ, nên chưa thể kết luận overfitting.",
    0.7, 1.58, 5.88, 3.25, bp.TEAL,
)
reading_box(
    slide,
    "C — Độ sâu",
    "Bước cải thiện lớn nhất xuất hiện khi tăng từ 1 lên 2 tầng: Mean Validation MSE giảm khoảng 95,8%. "
    "Ba và bốn tầng tiếp tục cải thiện nhưng lợi ích biên giảm. Đổi lại, thời gian mỗi lượt tăng từ "
    "khoảng 8,92 giây lên 13,22 giây.",
    6.78, 1.58, 5.88, 3.25, bp.ORANGE,
)
bp.metric_card(slide, 0.9, 5.22, 3.35, "B tốt nhất", "9 neuron", bp.TEAL, "Val MSE ≈ 3,74×10⁻⁴")
bp.metric_card(slide, 4.98, 5.22, 3.35, "C tốt nhất", "4 tầng", bp.ORANGE, "Val MSE ≈ 5,03×10⁻⁶")
bp.metric_card(slide, 9.05, 5.22, 3.35, "Tổng lượt", "72", bp.BLUE, "A:30 · B:30 · C:12")
bp.footer(slide, BASE_COUNT + 4)


# 20 — Test metrics interpretation
slide = bp.base_slide("Cách giải thích kết quả test", "Phụ lục trình bày")
bp.add_picture_fit(slide, ROOT / "results" / "plots" / "test" / "test_true_vs_pred.png",
                   0.55, 1.48, 5.7, 4.95)
reading_box(
    slide,
    "MSE = 3,26×10⁻⁶",
    "MSE phạt mạnh các sai số lớn do bình phương phần dư. Giá trị rất nhỏ cho thấy dự đoán gần nhãn thật.",
    6.58, 1.55, 2.9, 1.62, bp.BLUE,
)
reading_box(
    slide,
    "MAE = 0,001424",
    "Trung bình, độ lệch tuyệt đối giữa ŷ và y chỉ khoảng 0,0014 theo đơn vị đầu ra Gaussian.",
    9.72, 1.55, 2.9, 1.62, bp.TEAL,
)
reading_box(
    slide,
    "RMSE = 0,001806",
    "RMSE cùng đơn vị với y, vì vậy dễ diễn giải hơn MSE và vẫn nhạy với điểm sai số lớn.",
    6.58, 3.43, 2.9, 1.62, bp.ORANGE,
)
reading_box(
    slide,
    "R² = 0,999079",
    "Mô hình giải thích hơn 99,9% độ biến thiên của y trên 100 mẫu test độc lập.",
    9.72, 3.43, 2.9, 1.62, bp.GREEN,
)
bp.textbox(slide, "Các điểm càng sát đường chéo y = ŷ thì dự đoán càng chính xác.",
           6.75, 5.6, 5.65, 0.5, 15, bp.NAVY, True, align=PP_ALIGN.CENTER)
bp.textbox(slide, "Điểm quan trọng: test không được dùng để chọn kiến trúc hay checkpoint.",
           6.75, 6.15, 5.65, 0.38, 13, bp.BLUE, True, align=PP_ALIGN.CENTER)
bp.footer(slide, BASE_COUNT + 5)


# 21 — Demo and Q&A
slide = bp.base_slide("Kịch bản demo & câu hỏi thường gặp", "Phụ lục trình bày")
reading_box(
    slide,
    "Demo trong 2–3 phút",
    "1. Mở generate_data.py và chỉ công thức Gaussian, seed 42.\n"
    "2. Mở model.py và giải thích hidden_layers tạo mạng tùy biến.\n"
    "3. Mở train.py và chỉ forward → loss → backward → step.\n"
    "4. Mở results/*.csv để chứng minh từng lượt chạy có log.\n"
    "5. Chạy evaluate_best_model.py và trình bày metric test.",
    0.7, 1.58, 5.78, 4.75, bp.BLUE,
)
reading_box(
    slide,
    "Câu hỏi có thể gặp",
    "• Vì sao dùng Tanh? Hàm trơn, phù hợp xấp xỉ bề mặt liên tục.\n"
    "• Vì sao dùng validation? Để chọn model mà không làm nhiễm test.\n"
    "• Underfitting là gì? Train và validation error đều cao.\n"
    "• Overfitting là gì? Train error thấp nhưng validation error tăng.\n"
    "• Vì sao chạy nhiều seed? Để đo độ ổn định trước khởi tạo ngẫu nhiên.\n"
    "• Vì sao 4 tầng tốt? Năng lực biểu diễn cao hơn trong cấu hình khảo sát.",
    6.82, 1.58, 5.82, 4.75, bp.TEAL,
)
bp.textbox(slide, "Lệnh demo:  python src\\evaluate_best_model.py",
           3.45, 6.48, 6.4, 0.35, 15, bp.NAVY, True, align=PP_ALIGN.CENTER)
bp.footer(slide, BASE_COUNT + 6)


bp.prs.core_properties.title = "Function Approximation with MLP — Detailed Version"
bp.prs.core_properties.subject = "Bản chi tiết phục vụ đọc và thuyết trình"
bp.prs.save(OUT)
print(f"Created {OUT} with {len(bp.prs.slides)} slides")
