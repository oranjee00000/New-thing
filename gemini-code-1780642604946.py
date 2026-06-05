import streamlit as st
import cv2
import numpy as np
import pytesseract
import re
from PIL import Image

# 스트림릿 페이지 설정 (모바일 최적화 레이아웃)
st.set_page_config(page_title="식품 라벨 종합 검증 시스템", layout="centered")

st.title("📱 식품 라벨 종합 검증 시스템")
st.write("한도견본과 현장 입고 라벨을 비교하여 형태, 색상, 글자 누락을 검사합니다.")

# 1. 파일 업로드 섹션
st.subheader("📋 이미지 등록")
ref_file = st.file_uploader("1. 한도견본(디자인 원본) 등록", type=["jpg", "jpeg", "png"])
test_file = st.file_uploader("2. 입고 라벨(현장 촬영 사진) 등록", type=["jpg", "jpeg", "png"])

# 한도견본 등록 즉시 모니터링 확인 기능
if ref_file:
    st.info("✅ 한도견본 디자인이 정상적으로 등록되었습니다.")
    ref_image_preview = Image.open(ref_file)
    st.image(ref_image_preview, caption="등록된 한도견본 견본", use_container_width=True)

if ref_file and test_file:
    st.write("---")
    if st.button("🔍 종합 정밀 검사 실행", type="primary"):
        with st.spinner("AI 분석 중... 잠시만 기다려 주세요 (색상/형태/글자 매칭)"):
            try:
                # 이미지 변환 (OpenCV 데이터 타입으로 바이트 읽기)
                ref_bytes = np.asarray(bytearray(ref_file.getvalue()), dtype=np.uint8)
                test_bytes = np.asarray(bytearray(test_file.getvalue()), dtype=np.uint8)
                
                img_ref = cv2.imdecode(ref_bytes, cv2.IMREAD_COLOR)
                img_test = cv2.imdecode(test_bytes, cv2.IMREAD_COLOR)

                # 그레이스케일 변환 (텍스트 및 형태 분석용)
                gray_ref = cv2.cvtColor(img_ref, cv2.COLOR_BGR2GRAY)
                gray_test = cv2.cvtColor(img_test, cv2.COLOR_BGR2GRAY)

                # --- [1] 색상 누락 검사 (HSV 영역 주황/레드 검출) ---
                hsv_ref = cv2.cvtColor(img_ref, cv2.COLOR_BGR2HSV)
                hsv_test = cv2.cvtColor(img_test, cv2.COLOR_BGR2HSV)
                
                lower_color = np.array([5, 50, 50])
                upper_color = np.array([20, 255, 255])
                
                mask_ref = cv2.inRange(hsv_ref, lower_color, upper_color)
                mask_test = cv2.inRange(hsv_test, lower_color, upper_color)
                
                color_score_ref = np.sum(mask_ref == 255)
                color_score_test = np.sum(mask_test == 255)
                color_status = "정상" if color_score_test > (color_score_ref * 0.15) else "색상 왜곡/누락 의심"

                # --- [2] 로고 및 디자인 배치 구조 검사 (ORB 특징점 매칭) ---
                orb = cv2.ORB_create()
                kp1, des1 = orb.detectAndCompute(gray_ref, None)
                kp2, des2 = orb.detectAndCompute(gray_test, None)
                
                layout_status = "디자인 형태/위치 변형 의심"
                if des1 is not None and des2 is not None:
                    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
                    matches = bf.match(des1, des2)
                    layout_score = len(matches) / max(len(des1), 1)
                    if layout_score > 0.10:
                        layout_status = "정상 (디자인 배치 일치)"

                # --- [3] 필수 글자 누락 검사 (OCR) ---
                custom_config = r'--oem 3 --psm 11'
                text_ref = pytesseract.image_to_string(gray_ref, lang='kor+eng', config=custom_config)
                text_test = pytesseract.image_to_string(gray_test, lang='kor+eng', config=custom_config)

                def clean_text(text):
                    return re.sub(r'\s+', '', text)

                clean_ref = clean_text(text_ref)
                clean_test = clean_text(text_test)

                keywords = ["식품유형", "품목보고번호", "제조원", "원재료명", "대두함유", "소비기한", "영양정보"]
                missing_keywords = [kw for kw in keywords if kw in clean_ref and kw not in clean_test]

                # --- 스마트폰 화면 결과 리포트 출력 ---
                st.subheader("📊 종합 분석 결과")
                
                # 메트릭 대시보드 형태 시각화
                col1, col2 = st.columns(2)
                with col1:
                    st.metric(label="🎨 색상 검증 결과", value=color_status)
                with col2:
                    st.metric(label="📐 레이아웃/위치", value="정상" if "정상" in layout_status else "위험")

                # 종합 판정 알림창
                if color_status == "정상" and "정상" in layout_status and not missing_keywords:
                    st.success("🎉 종합 판정 결과: [적합] - 안심하고 입고하셔도 좋습니다.")
                else:
                    st.error("⚠️ 종합 판정 결과: [부적합 및 검토 필요]")

                # 세부 항목 내역 펼치기
                with st.expander("🔎 상세 문자 판독 내역 확인"):
                    if missing_keywords:
                        st.warning(f"❌ 누락 의심 필수항목: {', '.join(missing_keywords)}")
                    else:
                        st.success("✅ 필수 표시 항목 문자가 모두 정상 매칭되었습니다.")
                    
                    st.text_area("현장 사진에서 인식된 전체 텍스트 내용", value=text_test.strip(), height=200)

            except Exception as e:
                st.error(f"⚠️ 엔진 구동 오류: {e}")
                st.info("💡 깃허브 저장소에 packages.txt 파일(tesseract-ocr 기입)이 정상 수록되었는지 체크해 주세요.")
