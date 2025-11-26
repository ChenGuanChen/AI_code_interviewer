import os
import asyncio
import importlib
import importlib.metadata

# --- Workaround for Python 3.9 + google-genai expecting packages_distributions ---
try:
    _ = importlib.metadata.packages_distributions
except AttributeError:
    try:
        import importlib_metadata  # needs `pip install importlib-metadata`
        importlib.metadata.packages_distributions = importlib_metadata.packages_distributions
    except Exception:
        # 如果失敗，先讓程式繼續跑；真的不行 SDK 會再拋更明確的錯
        pass

from google import genai
from google.genai import types
import simpleaudio as sa
from dotenv import load_dotenv
import wave
import pyvts

load_dotenv()

# =============== VTS Hotkey Mapping ===============
# 你要在 VTube Studio 先建這四個 Hotkey，名稱要剛好是 "5" "3" "1" "8"
VTS_HOTKEY_MAPPING = {
    "WARM_UP": "5",          # 自我介紹、暖身
    "PROBLEM_SOLVING": "3",  # 題目講解
    "OPTIMIZATION": "1",     # 最佳化/延伸提問
    "REFLECTION": "8",       # 面試反思、總結
}

# =============== Gemini Client ===============
def make_gemini_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("環境變數 GEMINI_API_KEY 沒有設定，請在 .env 或 shell 中設定你的 Gemini API key。")
    client = genai.Client(api_key=api_key)
    return client

def gemini_chat(client: genai.Client, stage: str, user_text: str) -> str:
    """
    使用 Gemini 文字模型生成面試官的回覆 / 追問。
    會在最後一行附上「（決定進入XXX環節）」做為下一階段判斷標記。
    """
    system_prompt = f"""
你是一位友善但嚴謹的軟體工程師面試官。
現在的面試階段是：{stage}。

請根據候選人的回答，給出簡短回饋並提出一句追問。

⚠️ 無論候選人回答內容為何，請務必在回覆的「最後一行」加上：
「（決定進入{stage}環節）」。

這句話必須完全照括號內的格式輸出，做為程式判斷是否前往下一階段的訊號。
請使用繁體中文，總長度（不含最後那一句標記）控制在 2～4 句。
"""

    contents = [
        {"role": "user", "parts": [{"text": system_prompt}]},
        {"role": "user", "parts": [{"text": f"候選人剛剛說：{user_text}"}]},
    ]
    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=contents,
    )

    text = (resp.text or "").strip()

    # 安全保險：如果模型沒照做，這邊強制補上一行
    marker = f"決定進入{stage}環節"
    if marker not in text:
        # 確保最後一行就是標記
        if text:
            text += "\n"
        text += f"（{marker}）"

    return text

def gemini_tts_to_wav(client: genai.Client, text: str, filename: str = "out.wav") -> str:
    """
    使用 Gemini 2.5 TTS 產生語音，並存成 wav 檔。
    參考官方範例：https://ai.google.dev/gemini-api/docs/speech-generation
    """
    # 這裡可以改成你喜歡的 voice_name，例如 'Kore', 'Puck', ...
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

    # 寫成 wav 檔（PCM 24kHz, 16bit, mono）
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
    time.sleep(0.2)   # 等 VLC 初始化
    while p.is_playing():
        time.sleep(0.1)

# =============== pyvts: 控制 VTube Studio 表情 / 動作 ===============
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

# =============== 主流程：簡化版 AI 面試官 ===============
STAGES = [
    ("WARM_UP", "暖身 / 自我介紹"),
    ("PROBLEM_SOLVING", "問題解決"),
    ("OPTIMIZATION", "最佳化 / 延伸思考"),
    ("REFLECTION", "自我反思 / 結語"),
]

async def main():
    # 先準備好 Gemini，就不用每次重建
    client = make_gemini_client()
    print("✅ 已建立 Gemini Client。")
    print("（第一次使用 pyvts 時，請先在 VTS 跳出的視窗按『允許』插件）")

    for stage_key, stage_zh in STAGES:
        print()
        print(f"============ 面試階段：{stage_zh} ============")

        # 🔁 每一個階段都重新連一次 VTS，避免上一條連線被關掉造成 Broken pipe / 1002
        try:
            vts = await connect_vts()
            await trigger_stage_hotkey(vts, stage_key)
        except Exception as e:
            print(f"[VTS] 連線或觸發 hotkey 時出錯（會略過表情，但繼續面試流程）：{e}")
        finally:
            # 如果 vts 存在就關掉
            try:
                await vts.close()
            except Exception:
                pass

        # 目前沒有 Whisper，先用文字模擬候選人回答
        user_answer = input(f"[你 = 候選人] 在「{stage_zh}」階段，你的回答是：\n> ")

        # Gemini 生文字回覆
        reply = gemini_chat(client, stage_zh, user_answer)
        print("\n[AI 面試官文字回覆]\n", reply)

        # Gemini TTS → 存成 wav → 播放
        print("🎙 產生並播放 AI 面試官語音中...")
        wav_path = gemini_tts_to_wav(client, reply, filename="ai_interviewer_reply.wav")
        play_audio_vlc(wav_path)

    print("\n✅ 所有階段跑完，Demo 結束。")


if __name__ == "__main__":
    asyncio.run(main())
