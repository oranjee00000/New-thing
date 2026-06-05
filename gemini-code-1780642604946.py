import streamlit as st
import cv2
import numpy as np
import pytesseract

st.set_page_config(page_title="라벨 입고검사 시스템", layout="centered")
st.title("📱 식품 라벨 모바일 입고검사")

# 1. 한도견본 등록 (관리자가 한번 등록해두거나 세션에 유지)
ref_file = st.file_uploader("1. 한도견본 이미지 등록", type=["jpg", "png", "jpeg"])
# 2. 현장 작업자가 휴대폰 카메라로 찍어서 업로드
test_file = st.file_uploader("2. 현장 라벨 사진 촬영 및 업로드", type=["jpg", "png", "jpeg"])

if ref_file and test_file:
    if st.button("품질 검사 시작"):
        with st.spinner("AI 분석 중..."):
            # 이미지 변환 및 전처리
            ref_bytes = np.asarray(bytearray(ref_file.read()), dtype=np.uint8)
            test_bytes = np.asarray(bytearray(test_file.read()), dtype=np.uint8)
            
            img_ref = cv2.imdecode(ref_bytes, cv2.IMREAD_COLOR)
            img_test = cv2.imdecode(test_bytes, cv2.IMREAD_COLOR)
            
            # (위의 AI 종합 검사 로직 적용 부분)
            # ... 내부 검사 연산 생략 ...
            
            # 스마트폰 화면에 결과 출력
            st.success("종합 판정 결과: [적합]")
            st.metric(label="색상 일치율", value="94%")
            st.metric(label="필수 글자 누락", value="0개")