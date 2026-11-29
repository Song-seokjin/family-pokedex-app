from __future__ import annotations

import html
import hashlib

import requests
import streamlit as st
import torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModelForImageClassification
from streamlit_back_camera_input import back_camera_input


MODEL_ID = "skshmjn/Pokemon-classifier-gen9-1025"
POKEAPI = "https://pokeapi.co/api/v2"

st.set_page_config(page_title="우리 가족 포켓몬 도감", page_icon="⚡", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Jua&family=Noto+Sans+KR:wght@400;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Noto Sans KR', sans-serif; }
.stApp { background: linear-gradient(135deg,#fbfcff,#fff7f2); }
.block-container { max-width: 780px; padding-top: 1.2rem; }
.hero { text-align:center; padding:12px 8px 18px; }
.hero h1 { font-family:'Jua',sans-serif; color:#536be5; font-size:clamp(36px,8vw,54px); margin:4px 0 8px; }
.hero p { font-size:16px; color:#69728a; margin:0; }
.result-card { display:flex; align-items:center; gap:15px; background:#fff; border-radius:20px; padding:15px; margin:12px 0; box-shadow:0 7px 24px #34447712; }
.result-card.best { border:2px solid #ffd86e; background:linear-gradient(110deg,#fffdf5,#fff); }
.pokemon-art { width:94px; height:94px; object-fit:contain; background:#f3f5ff; border-radius:18px; }
.rank { color:#596fe8; font-size:13px; font-weight:800; }
.dex { color:#9299aa; font-size:12px; margin-top:4px; }
.entry h2 { font-size:24px; margin:2px 0; color:#252c42; }
.type { color:#596fe8; font-size:13px; font-weight:700; }
.entry p { line-height:1.6; color:#596174; margin:8px 0; }
.confidence { font-size:12px; color:#9299aa; }
.info-card { background:white; border-radius:16px; padding:14px 17px; color:#64708a; font-size:14px; }
@media(max-width:520px) { .result-card{gap:10px;padding:12px}.pokemon-art{width:76px;height:76px}.entry h2{font-size:21px}.entry p{font-size:13px} }
</style>
<div class="hero"><h1>우리 가족 포켓몬 도감</h1><p>사진을 찍고, 오늘 만난 포켓몬을 알아봐요!</p></div>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="포켓몬 인식 도감을 준비하고 있어요. 처음에는 잠시 기다려 주세요!")
def load_model():
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
    model.eval()
    return processor, model


@st.cache_data(show_spinner=False, ttl=24 * 60 * 60)
def get_pokemon(dex_id: int):
    response = requests.get(f"{POKEAPI}/pokemon/{dex_id}", timeout=12)
    response.raise_for_status()
    pokemon = response.json()
    species_response = requests.get(pokemon["species"]["url"], timeout=12)
    species_response.raise_for_status()
    species = species_response.json()
    names = {item["language"]["name"]: item["name"] for item in species["names"]}
    flavor = next((item["flavor_text"].replace("\n", " ").replace("\f", " ")
                   for item in species["flavor_text_entries"]
                   if item["language"]["name"] == "ko"), "한국어 도감 설명을 찾지 못했어요.")
    korean_types = {"normal": "노말", "fire": "불꽃", "water": "물", "electric": "전기", "grass": "풀",
                    "ice": "얼음", "fighting": "격투", "poison": "독", "ground": "땅", "flying": "비행",
                    "psychic": "에스퍼", "bug": "벌레", "rock": "바위", "ghost": "고스트", "dragon": "드래곤",
                    "dark": "악", "steel": "강철", "fairy": "페어리"}
    types = " · ".join(korean_types.get(item["type"]["name"], item["type"]["name"])
                       for item in pokemon["types"])
    category = next((item["genus"] for item in species.get("genera", [])
                     if item["language"]["name"] == "ko"), "포켓몬")
    art = pokemon.get("sprites", {}).get("other", {}).get("official-artwork", {}).get("front_default")
    return {"name": names.get("ko", pokemon["name"]), "flavor": flavor, "types": types,
            "category": category, "art": art}


def identify(image: Image.Image):
    processor, model = load_model()
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    side = max(1, int(min(width, height) * 0.72))
    left = max(0, (width - side) // 2)
    top = max(0, (height - side) // 2)
    closeup = image.crop((left, top, min(width, left + side), min(height, top + side)))
    inputs = processor(images=[image, closeup], return_tensors="pt")
    with torch.inference_mode():
        logits = model(**inputs).logits
        scores = torch.softmax(logits, dim=-1).mean(dim=0)
        values, indices = torch.topk(scores, k=5)
    return list(zip(values.tolist(), indices.tolist()))


camera_photo = back_camera_input(height=360, width=700, key="pokemon_rear_camera")
uploaded_photo = st.file_uploader("또는 앨범에서 사진 고르기", type=["jpg", "jpeg", "png", "webp"])
chosen_photo = camera_photo if camera_photo is not None else uploaded_photo

if chosen_photo is not None:
    photo = Image.open(chosen_photo).convert("RGB")
    photo_signature = hashlib.sha256(photo.tobytes()).hexdigest()
    st.image(photo, caption="찍은 사진", use_container_width=True)
    if st.button("🔎 어떤 포켓몬인지 찾아보기", type="primary", use_container_width=True):
        try:
            with st.spinner("포켓몬을 찾고 있어요!"):
                st.session_state["pokemon_matches"] = identify(photo)
                st.session_state["pokemon_photo_signature"] = photo_signature
        except Exception as error:
            st.error("사진을 분석하지 못했어요. 잠시 후 다시 시도해 주세요.")
            st.caption(str(error))

matches = st.session_state.get("pokemon_matches")
if matches and chosen_photo is not None and st.session_state.get("pokemon_photo_signature") == photo_signature:
    st.subheader("두근두근, 어떤 포켓몬일까요?")
    for rank, (score, index) in enumerate(matches, start=1):
        dex_id = index + 1
        try:
            info = get_pokemon(dex_id)
            art_html = (f'<img class="pokemon-art" src="{html.escape(info["art"], quote=True)}" '
                        f'alt="{html.escape(info["name"])}">') if info["art"] else ""
            st.markdown(f"""
            <article class="result-card {'best' if rank == 1 else ''}">
              {art_html}<div class="entry"><div class="rank">{'가장 닮았어요' if rank == 1 else f'{rank}번째 후보'}</div>
              <div class="dex">전국도감 No. {dex_id:04d} · {html.escape(info['category'])}</div>
              <h2>{html.escape(info['name'])}</h2><div class="type">{html.escape(info['types'])}</div>
              <p>{html.escape(info['flavor'])}</p><div class="confidence">사진과 비슷할 가능성 {score * 100:.1f}%</div></div>
            </article>
            """, unsafe_allow_html=True)
        except (requests.RequestException, KeyError, ValueError):
            st.info(f"후보 {rank}: 전국도감 No. {dex_id:04d} · 도감 정보를 불러오지 못했어요.")

st.caption("후면 카메라를 우선 사용합니다. 포켓몬을 화면 가운데 크게 담으면 더 잘 찾을 수 있어요.")

st.markdown("""
<div class="info-card">📸 포켓몬 그림이나 피규어를 밝고 선명하게 찍어 주세요. 실제 장난감 사진은 인식이 어려울 수 있어요.<br>
🔒 사진은 포켓몬 찾기에 사용되며 앱이 따로 보관하지 않습니다. 이 앱이 실행되는 서버로 사진이 전송됩니다.</div>
""", unsafe_allow_html=True)
