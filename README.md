# Phân tích cảm xúc bình luận phim

Demo Streamlit phân loại bình luận phim tiếng Anh thành **Tích cực** hoặc **Tiêu cực**. Ứng dụng cho phép chọn mô hình (**Hồi quy logistic** hoặc **Naive Bayes**) và đặc trưng (**TF-IDF** hoặc **Bag of Words**) trong 4 pipeline đã huấn luyện sẵn, đồng thời hiển thị bảng so sánh kết quả của cả 4 tổ hợp trên cùng bình luận. Với tổ hợp đang chọn, ứng dụng còn giải thích **vì sao** có kết quả đó: công thức tính điểm, xác suất hai lớp và mức đóng góp của từng từ/cụm từ. Ứng dụng gọi lại `preprocess_text` trong `preprocess.py`, không huấn luyện lại mô hình và không gọi API bên ngoài.

## Yêu cầu

- Python 3.13.1 (môi trường đã dùng để chạy notebook và tạo mô hình).
- Các gói trong `requirements.txt`; riêng `scikit-learn` được ghim đúng phiên bản `1.8.0` của môi trường đó.

## Chạy ứng dụng

Tại thư mục gốc dự án:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Sau đó mở địa chỉ Streamlit in ra trong terminal (mặc định là <http://localhost:8501>).

## Cách dùng

1. Nhập một bình luận tiếng Anh, hoặc bấm một câu ví dụ để điền nhanh.
2. Chọn **Mô hình** (Hồi quy logistic / Naive Bayes) và **Đặc trưng** (TF-IDF / Bag of Words). Mặc định là Hồi quy logistic + TF-IDF.
3. Bấm **Dự đoán**.
4. Ứng dụng hiển thị nhãn **Tích cực** (màu xanh) hoặc **Tiêu cực** (màu đỏ), kèm xác suất của nhãn được dự đoán và văn bản sau tiền xử lý cho tổ hợp đang chọn, cùng bảng **So sánh 4 tổ hợp** và khối **Vì sao dự đoán như vậy?**.

Khối **Vì sao dự đoán như vậy?** trình bày cho tổ hợp đang chọn:

- Công thức tính điểm và phép thay số: `z = b + Σ wᵢ·xᵢ` với Hồi quy logistic, hoặc `Δ` (chênh lệch log-likelihood giữa hai lớp) với Naive Bayes.
- Xác suất của cả hai lớp `P(Tích cực)` và `P(Tiêu cực)`, cùng lý do xếp nhãn theo ngưỡng 50%.
- Bảng đóng góp `x·w` của từng từ/cụm từ (unigram, bigram): giá trị đặc trưng `x`, trọng số `w`, mức đóng góp (dương màu xanh đẩy về Tích cực, âm màu đỏ đẩy về Tiêu cực), hệ số chặn/chênh lệch log prior và tổng điểm.
- Cảnh báo khi xác suất chỉ cách ngưỡng 50% dưới 10 điểm phần trăm (dự đoán kém chắc chắn).

Sau khi đã dự đoán, đổi mô hình hoặc đặc trưng sẽ cập nhật ngay thẻ kết quả, bảng so sánh và khối giải thích cho tổ hợp đang chọn (không cần bấm lại). Nếu sửa nội dung bình luận thì cần bấm **Dự đoán** lại.

## Tệp trong dự án

- `app.py`: giao diện, bộ chọn mô hình/đặc trưng, logic dự đoán, bảng so sánh và khối giải thích đóng góp đặc trưng.
- `requirements.txt`: các thư viện cần thiết, ghim `scikit-learn==1.8.0`.
- `README.md`: hướng dẫn chạy.
- `preprocess.py`: tài nguyên có sẵn, được dùng lại nguyên vẹn.
- `models/logreg_tfidf.joblib`, `models/logreg_bow.joblib`, `models/nb_tfidf.joblib`, `models/nb_bow.joblib`: 4 pipeline đã huấn luyện sẵn, được dùng nguyên vẹn.
