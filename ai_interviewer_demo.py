import os
import asyncio
import importlib
import importlib.metadata

try:
    _ = importlib.metadata.packages_distributions
except AttributeError:
    try:
        import importlib_metadata 
        importlib.metadata.packages_distributions = importlib_metadata.packages_distributions
    except Exception:
        pass

from google import genai
from google.genai import types
import simpleaudio as sa
from dotenv import load_dotenv
import wave
import pyvts
import time
import requests

load_dotenv()
DOC_ID = os.getenv("DOC_ID")
USE_GOOGLE_DOC = True

VTS_HOTKEY_MAPPING = {
    "WARM_UP": "5",          # 自我介紹、暖身
    "PROBLEM_SOLVING": "3",  # 題目講解
    "OPTIMIZATION": "1",     # 最佳化/延伸提問
    "REFLECTION": "8",       # 面試反思、總結
}

def fetch_google_doc_text(doc_id: str) -> str:
    """
    把指定的 Google Doc 內容以純文字抓回來。
    doc_id 就是網址裡那串 ID。
    """
    url = f"https://docs.google.com/document/d/{doc_id}/export?format=txt"
    headers = {
        "User-Agent": "Mozilla/5.0"
    }
    r = requests.get(url, headers=headers, timeout=10)
    r.raise_for_status()  
    return r.text

def get_appended_text(old: str, new: str) -> str:
    """
    假設 new 是在 old 的後面「加了一些字」，
    回傳多出來的那一段；如果沒變就回傳空字串。
    如果編輯中間內容就比較難分辨，這版本先假設只會往後追加。
    """
    if not new.startswith(old):
        # 中間有被改過，只好直接全部丟回去
        return new.strip()
    extra = new[len(old):]
    return extra.strip()

def get_answer_from_google_doc(previous_doc_text: str) -> tuple[str, str]:
    """
    從 Google Doc 抓本階段的回答。
    previous_doc_text: 上一階段/上一次抓到的整份文件文字。
    回傳：(候選人回答, 最新整份文件文字)
    """
    input("請在 Google Doc 裡輸入回答，打完後回到這裡按 Enter 繼續...")

    new_doc_text = fetch_google_doc_text(DOC_ID)
    answer = get_appended_text(previous_doc_text, new_doc_text)

    if not answer:
        print("看起來文件內容沒有增加，我就先把整份文件當成回答。")
        answer = new_doc_text.strip()

    return answer, new_doc_text

# =============== Gemini Client ===============
def make_gemini_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("環境變數 GEMINI_API_KEY 沒有設定，請在 .env 或 shell 中設定你的 Gemini API key。")
    client = genai.Client(api_key=api_key)
    return client

def gemini_chat(client: genai.Client, stage: str, user_text: str, history: list[str]) -> str:
    """
    Gemini 回覆：
    - 有完整階段資訊（包含下一階段名稱）
    - 可能產生三種控制結果：
        1. （進入下一環節）
        2. （結束面試）
        3. 無標記 → 留在同階段
    - 回覆長度限制
    """

    stage_order = ["WARM_UP", "PROBLEM_SOLVING", "OPTIMIZATION", "REFLECTION"]
    zh_name = {
        "WARM_UP": "暖身 / 自我介紹",
        "PROBLEM_SOLVING": "問題解決",
        "OPTIMIZATION": "最佳化 / 延伸思考",
        "REFLECTION": "自我反思 / 結語",
    }

    if stage in stage_order:
        idx = stage_order.index(stage)
        next_stage = stage_order[idx + 1] if idx < len(stage_order)-1 else "END"
        next_stage_name = zh_name.get(next_stage, "結束面試")
    else:
        next_stage = "END"
        next_stage_name = "結束面試"

    # 用於對話記憶
    if history:
        history_text = "\n".join(history)
    else:
        history_text = "（目前尚未有對話紀錄）"

    system_prompt = f"""
你是一位友善且嚴謹的軟體工程師面試官。
面試的完整階段順序如下（請牢記這些名稱）：
1. WARM_UP → 暖身 / 自我介紹
2. PROBLEM_SOLVING → 問題解決
3. OPTIMIZATION → 最佳化 / 延伸思考
4. REFLECTION → 自我反思 / 結語
5. END → 結束面試
你現在位於階段：「{stage}」。
下一階段將會是：「{next_stage}」（{next_stage_name}）。
以下是目前所有重要對話記錄：
{history_text}
請根據候選人的最新回答，輸出：
1. 2～3 句繁體中文的回覆（包含簡短回饋 + 一個追問），限 120 字內。
2. 最後判斷：
   - 若內容充分 → 在最後一行加上「（進入下一環節）」
   - 若認為候選人不適合或面試應結束 → 最後一行加上「（結束面試）」
   - 若需要更多資訊 → 不加任何標記（保持在本階段）
控制行必須獨立一行，且格式完全一致。
音檔不應包含控制字，因此控制行將只供程式判斷，不供語音朗讀。
"""

    contents = [
        {"role": "user", "parts": [{"text": system_prompt}]},
        {"role": "user", "parts": [{"text": f"候選人最新回答：{user_text}"}]},
    ]

    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=contents,
    )

    text = (resp.text or "").strip()

    if "進入下一" in text and "（進入下一環節）" not in text:
        text += "\n（進入下一環節）"
    if "結束面試" in text and "（結束面試）" not in text:
        text += "\n（結束面試）"

    return text

def gemini_tts_to_wav(client: genai.Client, txt: str, filename: str = "out.wav") -> str:
    """
    使用 Gemini 2.5 TTS 產生語音，並存成 wav 檔。
    參考官方範例：https://ai.google.dev/gemini-api/docs/speech-generation
    """
    def clean_text_for_tts(text: str) -> str:
        lines = text.splitlines()
        cleaned = [
            l for l in lines 
            if "進入下一環節" not in l and "結束面試" not in l
        ]
        return "\n".join(cleaned).strip()
    text = clean_text_for_tts(txt)
    response = client.models.generate_content(
        model="gemini-2.5-flash-preview-tts",
        contents=text,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name="Kore",
                    )
                )
            ),
        ),
    )
    data = response.candidates[0].content.parts[0].inline_data.data

    with wave.open(filename, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(data)

    return filename


import vlc
import time

def play_audio_vlc(path):
    p = vlc.MediaPlayer(path)
    p.play()
    time.sleep(0.2) 
    while p.is_playing():
        time.sleep(0.1)


async def connect_vts():
    plugin_info = {
        "plugin_name": "test_control",
        "developer": "you",
        "authentication_token_path": "./vts_token.txt",
    }
    vts = pyvts.vts(plugin_info=plugin_info)
    await vts.connect()
    await vts.request_authenticate_token()
    await vts.request_authenticate()
    return vts


async def trigger_stage_hotkey(vts: pyvts.vts, stage_key: str):
    """
    根據 stage key（例如 "WARM_UP"）去觸發對應的 VTS hotkey 名稱。
    """
    hotkey_name = VTS_HOTKEY_MAPPING.get(stage_key)
    if not hotkey_name:
        print(f"[VTS] 找不到對應 hotkey: {stage_key}")
        return
    req = vts.vts_request.requestTriggerHotKey(hotkey_name)
    await vts.request(req)


STAGES = [
    ("WARM_UP", "暖身 / 自我介紹"),
    ("PROBLEM_SOLVING", "問題解決"),
    ("OPTIMIZATION", "最佳化 / 延伸思考"),
    ("REFLECTION", "自我反思 / 結語"),
]

async def main():
    client = make_gemini_client()
    print("✅ 已建立 Gemini Client。")
    print("（第一次使用 pyvts 時，請先在 VTS 跳出的視窗按『允許』插件）")

    conversation_history: list[str] = []
    previous_doc_text = ""

    for stage_key, stage_zh in STAGES:
        print()
        print(f"============ 面試階段：{stage_zh} ============")
        conti = 0

        while(1):
            try:
                vts = await connect_vts()
                await trigger_stage_hotkey(vts, stage_key)
            except Exception as e:
                print(f"[VTS] 連線或觸發 hotkey 時出錯（會略過表情，但繼續面試流程）：{e}")
            finally:
                try:
                    await vts.close()
                except Exception:
                    pass

            if USE_GOOGLE_DOC:
                user_answer, previous_doc_text = get_answer_from_google_doc(previous_doc_text)
            elif conti > 0:
                user_answer = input("> （同階段）你的回答： ")
            else:
                user_answer = input(f"[你 = 候選人] 在「{stage_zh}」階段，你的回答是：\n> ")

            reply = gemini_chat(client, stage_zh, user_answer, conversation_history)
            print("\n[AI 面試官文字回覆]\n", reply)

            history_entry = f"\n候選人：{user_answer}\n面試官：{reply}\n"
            conversation_history.append(history_entry)

            print("🎙 產生並播放 AI 面試官語音中...")
            wav_path = gemini_tts_to_wav(client, reply, filename="ai_interviewer_reply.wav")
            play_audio_vlc(wav_path)

            if "（進入下一環節）" in reply:
                conti = 0
                break
            elif "（結束面試）" in reply:
                conti = -1
                break
            else:
                conti = 1
        if conti < 0:
            break

    print("\n✅ 所有階段跑完，Demo 結束。")


if __name__ == "__main__":
    asyncio.run(main())
