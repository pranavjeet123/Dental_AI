# import gradio as gr
# import torch
# from PIL import Image
# from transformers import pipeline

# MODEL_ID = "google/medgemma-1.5-4b-it"

# # Load the model once at startup (not per request — that would be painfully slow)
# pipe = pipeline(
#     "image-text-to-text",
#     model=MODEL_ID,
#     torch_dtype=torch.bfloat16,
#     device="cuda",
# )

# DISCLAIMER = (
#     "⚠️ Research/educational use only. Outputs are NOT a medical diagnosis "
#     "and must not be used for clinical decisions."
# )

# def analyze(image: Image.Image, question: str):
#     if image is None:
#         return "Please upload an image."
#     if not question or not question.strip():
#         question = "Describe this medical image."

#     messages = [
#         {
#             "role": "user",
#             "content": [
#                 {"type": "image", "image": image},
#                 {"type": "text", "text": question},
#             ],
#         }
#     ]
#     output = pipe(text=messages, max_new_tokens=512)
#     return output[0]["generated_text"][-1]["content"]

# with gr.Blocks(title="MedGemma 1.5 Demo") as demo:
#     gr.Markdown("# 🩺 MedGemma 1.5 4B Demo")
#     gr.Markdown(DISCLAIMER)

#     with gr.Row():
#         with gr.Column():
#             image_in = gr.Image(type="pil", label="Medical image")
#             question_in = gr.Textbox(
#                 label="Your question",
#                 value="Describe this X-ray.",
#                 lines=2,
#             )
#             run_btn = gr.Button("Analyze", variant="primary")
#         with gr.Column():
#             output = gr.Textbox(label="Model response", lines=15)

#     run_btn.click(analyze, inputs=[image_in, question_in], outputs=output)

# demo.launch()



# //cpu mein chalaoonga re !!! Pessa bachaunga , bflot 16 kiya na  :P , Sabrrrrr karney ka 

import gradio as gr
import torch
from PIL import Image
from transformers import pipeline

MODEL_ID = "google/medgemma-1.5-4b-it"

# Auto-detect hardware
if torch.cuda.is_available():
    device = "cuda"
    dtype = torch.bfloat16
    max_tokens = 512
else:
    device = "cpu"
    dtype = torch.float32     # bf16 on CPU is flaky
    max_tokens = 200          # keep CPU latency bearable

print(f"Loading MedGemma on {device} with dtype={dtype}...")
pipe = pipeline(
    "image-text-to-text",
    model=MODEL_ID,
    torch_dtype=dtype,
    device=device,
)
print("Model loaded.")

DISCLAIMER = (
    "⚠️ Research/educational use only. Outputs are NOT a medical diagnosis "
    "and must not be used for clinical decisions."
)
CPU_WARNING = (
    "⏳ Running on CPU — each response takes 5-8 minutes. "
    "JYADA USE NAHI KARNEY KA , BOOHAT DANGER HAI"
)

def analyze(image: Image.Image, question: str):
    if image is None:
        return "Please upload an image."
    if not question or not question.strip():
        question = "Describe this medical image."

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": question},
            ],
        }
    ]
    output = pipe(text=messages, max_new_tokens=max_tokens)
    return output[0]["generated_text"][-1]["content"]

with gr.Blocks(title="MedGemma 1.5 Demo") as demo:
    gr.Markdown("# 🩺 MedGemma 1.5 4B Demo")
    gr.Markdown(DISCLAIMER)
    if device == "cpu":
        gr.Markdown(CPU_WARNING)

    with gr.Row():
        with gr.Column():
            image_in = gr.Image(type="pil", label="Medical image")
            question_in = gr.Textbox(
                label="Your question",
                value="Describe this Oral Issue.",
                lines=2,
            )
            run_btn = gr.Button("Analyze", variant="primary")
        with gr.Column():
            output = gr.Textbox(label="Model response", lines=15)

    run_btn.click(analyze, inputs=[image_in, question_in], outputs=output)

demo.launch()


