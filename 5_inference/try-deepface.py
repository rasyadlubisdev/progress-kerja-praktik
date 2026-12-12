import cv2
import numpy as np
from deepface import DeepFace
import os
import json
import glob

REF_DIR = '5_inference/ref'
TEST_DIR = '5_inference/test'
RESULTS_DIR = '5_inference/results'

os.makedirs(RESULTS_DIR, exist_ok=True)

def get_image_paths(directory):
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.gif', '*.bmp']
    paths = []
    for ext in image_extensions:
        paths.extend(glob.glob(os.path.join(directory, ext)))
    return sorted(paths)

try:
    # Pre-load Facenet model
    _ = DeepFace.build_model(model_name="Facenet")

    ref_image_paths = get_image_paths(REF_DIR)
    test_image_paths = get_image_paths(TEST_DIR)

    if not ref_image_paths:
        raise IndexError(f"No reference images found in '{REF_DIR}'")
    if not test_image_paths:
        raise IndexError(f"No test images found in '{TEST_DIR}'")

    # Validate reference image
    ref_path = ref_image_paths[0]
    if not os.path.exists(ref_path):
        raise FileNotFoundError(f"Reference image not found: {ref_path}")

    ref_img_check = cv2.imread(ref_path)
    if ref_img_check is None:
        raise ValueError(f"Cannot read reference image: {ref_path}")

    try:
        ref_faces = DeepFace.extract_faces(img_path=ref_path, enforce_detection=True, anti_spoofing=True)
        if not ref_faces:
            raise ValueError(f"No face detected in reference image: {ref_path}")

        if not all(face_obj["is_real"] is True for face_obj in ref_faces):
            print(f"Warning: Reference image contains SPOOF face")
    except Exception as face_detect_e:
        raise ValueError(f"Error detecting face in reference image: {face_detect_e}")


    all_verification_results = []

    for test_path in test_image_paths:
        try:
            verification_result = DeepFace.verify(img1_path=ref_path, img2_path=test_path, model_name="Facenet", enforce_detection=False)
            extracted_faces_test = DeepFace.extract_faces(img_path=test_path, enforce_detection=False, anti_spoofing=True)

            result_entry = {
                "reference_image": os.path.basename(ref_path),
                "test_image": os.path.basename(test_path),
                "verification": verification_result,
                "anti_spoofing_results": []
            }
            if extracted_faces_test:
                for face_info in extracted_faces_test:
                    result_entry["anti_spoofing_results"].append({
                        "facial_area": face_info["facial_area"],
                        "is_real": face_info.get("is_real"),
                        "real_score": face_info.get("real_score")
                    })
            all_verification_results.append(result_entry)

            # Draw visual output
            img = cv2.imread(test_path)
            if img is None:
                continue

            if extracted_faces_test:
                for face_info in extracted_faces_test:
                    x, y, w, h = face_info['facial_area']['x'], face_info['facial_area']['y'], face_info['facial_area']['w'], face_info['facial_area']['h']

                    # Determine color: green=verified, red=not verified, orange=spoof
                    color = (0, 255, 0)
                    if not verification_result['verified']:
                        color = (0, 0, 255)

                    is_real = face_info.get("is_real")
                    if is_real is not None and not is_real:
                        color = (0, 165, 255)
                        if not verification_result['verified']:
                            color = (0, 0, 255)

                    cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)

                    text_lines = [f"Verified: {verification_result['verified']}"]
                    if is_real is not None:
                        real_score_val = face_info.get('real_score')
                        real_score_str = f"{real_score_val:.2f}" if isinstance(real_score_val, (int, float)) else "N/A"
                        text_lines.append(f"Real: {is_real} (Score: {real_score_str})")

                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 0.6
                    font_thickness = 1
                    line_height = int(1.2 * cv2.getTextSize("Test", font, font_scale, font_thickness)[0][1])

                    for i, text_line in enumerate(text_lines):
                        (text_width, text_height), baseline = cv2.getTextSize(text_line, font, font_scale, font_thickness)
                        text_y = y - 10 - (len(text_lines) - 1 - i) * line_height
                        cv2.rectangle(img, (x, text_y - text_height - baseline - 5), (x + text_width + 5, text_y + 5), color, -1)
                        cv2.putText(img, text_line, (x + 5, text_y - baseline), font, font_scale, (255, 255, 255), font_thickness, cv2.LINE_AA)


            output_image_name = f"verified_spoof_{os.path.basename(test_path)}"
            output_image_path = os.path.join(RESULTS_DIR, output_image_name)
            cv2.imwrite(output_image_path, img)

        except Exception as e:
            print(f"An error occurred while processing {test_path}: {e}")

    final_result_file_path = os.path.join(RESULTS_DIR, 'all_verification_results.json')
    with open(final_result_file_path, 'w') as f:
        json.dump(all_verification_results, f, indent=4)
    print(f"Results saved: {final_result_file_path}")

except IndexError as ie:
    print(f"Error: {ie}")
except FileNotFoundError as fnfe:
    print(f"File Error: {fnfe}")
except ValueError as ve:
    print(f"Value Error: {ve}")
except Exception as e:
    print(f"An unexpected error occurred: {e}")