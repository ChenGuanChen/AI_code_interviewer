import os
import wave

from google import genai
from google.genai import types
from dotenv import load_dotenv


# --- 小工具：把 PCM 寫成 wav 檔 ---
def save_wave(filename: str, pcm: bytes, channels: int = 1,
              rate: int = 24000, sample_width: int = 2) -> None:
    """
    將 Gemini TTS 回傳的 PCM raw data 存成 .wav 檔
    """
    with wave.open(filename, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(rate)
        wf.writeframes(pcm)


def get_client() -> genai.Client:
    """
    建立 Gemini Client，會從環境變數 GEMINI_API_KEY 讀 key
    """
    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("請先在環境變數設定 GEMINI_API_KEY 再執行。")

    # 新版 google-genai 用法：用環境變數就好，這邊直接建 Client
    client = genai.Client(api_key=api_key)
    return client


# --- 測試 1：純文字 LLM ---
def test_text_generation(client: genai.Client) -> None:
    print("=== 測試：Gemini 文字生成 ===")
    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents="用繁體中文跟我打個招呼，順便說一句勉勵面試者的話。"
    )
    print("LLM 回應：")
    print(resp.text)


# --- 測試 2：TTS 產生 wav 檔 ---
def test_tts_generation(client: genai.Client, text: str,
                        filename: str = "test_tts_out.wav") -> None:
    print("\n=== 測試：Gemini TTS ===")
    print(f"要唸的文字：{text}")

    response = client.models.generate_content(
        model="gemini-2.5-flash-preview-tts",
        contents=text,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name="Kore",  # 官方文件裡的其中一個預設 voice
                    )
                )
            ),
        ),
    )

    # 從 response 把 audio bytes 拿出來
    data = response.candidates[0].content.parts[0].inline_data.data
    save_wave(filename, data)

    print(f"TTS 已輸出到檔案：{filename}")
    print("你可以用 `aplay test_tts_out.wav` 或用任何播放器打開聽聽看。")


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
        play_wav(wav_path)

    print("\n✅ 所有階段跑完，Demo 結束。")


if __name__ == "__main__":
    main()
