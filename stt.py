import whisper
import json
import os

# Model load karo (chhota model test ke liye use kar sakte ho: "small", "medium")
model = whisper.load_model("small")

# Audio folder ka path
audio_folder = "audios"

# Output folder
output_folder = "jsons"
os.makedirs(output_folder, exist_ok=True)

# Folder ke andar ke saare files loop karo
for audio_file in os.listdir(audio_folder):
    if audio_file.endswith(".mp3") or audio_file.endswith(".wav"):  # sirf audio files
        file_path = os.path.join(audio_folder, audio_file)

        print(f"🔄 Processing: {audio_file}...")

        # Transcribe
        result = model.transcribe(
            audio=file_path,
            language="hi",
            task="translate",
            word_timestamps=False
        )

        # Chunks banao
        chunks = []
        for idx, segment in enumerate(result["segments"]):
            chunks.append({
                "number": idx + 1,
                "start": segment["start"],
                "end": segment["end"],
                "text": segment["text"]
            })

        # Metadata
        chunks_with_metadata = {
            "chunks": chunks,
            "text": result["text"]
        }

        # JSON file ka naam banao (same naam as audio, but .json extension)
        audio_name = os.path.splitext(audio_file)[0]
        json_file = os.path.join(output_folder, f"{audio_name}.json")

        # Save JSON
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(chunks_with_metadata, f, ensure_ascii=False, indent=4)

        print(f"✅ Saved: {json_file}")

print("🎉 All audios processed successfully!")
