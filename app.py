"""
Ứng dụng Demo nhận diện chữ số viết tay (Thành viên 2 phụ trách phần UI, Lead tích hợp cuối).

Chạy thử:
    streamlit run app.py
"""

import streamlit as st
from src.preprocessing import extract_digits
from src.model import load_trained_model, predict_batch

st.set_page_config(page_title="Nhận diện chữ số viết tay", layout="centered")
st.title("Nhận diện chữ số viết tay")
st.info("Khung ứng dụng đang chờ hoàn thiện module tiền xử lý (TV1) và mô hình (TV2).")

# TODO (TV2):
# 1. Cho phép người dùng upload ảnh (jpg/png) hoặc vẽ trực tiếp trên canvas.
# 2. Đọc ảnh thành numpy.ndarray (BGR), gọi extract_digits(image).
# 3. Load model bằng load_trained_model() và dự đoán qua predict_batch().
# 4. Vẽ bounding box + nhãn dự đoán lên ảnh gốc và hiển thị kết quả + độ tin cậy.
