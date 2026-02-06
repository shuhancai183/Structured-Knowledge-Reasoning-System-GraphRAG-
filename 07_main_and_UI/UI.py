import gradio as gr
#from new_fina_step import query_graphrag

def list_to_three_columns(items):
    if not items:
        return ""

    columns = 3
    rows = (len(items) + columns - 1) // columns

    html = "<div style='display: flex; gap: 40px;'>"

    for col in range(columns):
        start = col * rows
        end = start + rows
        sub = items[start:end]

        html += "<div>"
        for item in sub:
            html += f"<div>• {item}</div>"
        html += "</div>"

    html += "</div>"
    return html

def list_to_single_column(items):
    if not items:
        return ""
    return "\n".join([f"- {i}" for i in items])

def chat_fn(question):
    if not question.strip():
        return "Please enter a question."

    data = query_graphrag(question)

    ans = data.get("answer")
    nodes_html = list_to_three_columns(data.get("matched"))
    urls_md = list_to_single_column(data.get("urls"))

    output = f"""
## 🧠 LLM Answer
{ans}

---

## 🔗 Matched Nodes (3 columns)
{nodes_html}

---

## 🌐 URLs
{urls_md}
"""
    return output

with gr.Blocks() as demo:
    gr.Markdown("## **GraphRAG Chat Demo**")

    with gr.Row():
        question_box = gr.Textbox(
            label="Enter your question",
            placeholder="Type something...",
            lines=2
        )

    output_md = gr.Markdown()

    submit_btn = gr.Button("Submit")

    submit_btn.click(chat_fn, inputs=question_box, outputs=output_md)

demo.launch(server_name="0.0.0.0", server_port=7860)
import gradio as gr
#from new_fina_step import query_graphrag

def list_to_three_columns(items):
    if not items:
        return ""

    columns = 3
    rows = (len(items) + columns - 1) // columns

    html = "<div style='display: flex; gap: 40px;'>"

    for col in range(columns):
        start = col * rows
        end = start + rows
        sub = items[start:end]

        html += "<div>"
        for item in sub:
            html += f"<div>• {item}</div>"
        html += "</div>"

    html += "</div>"
    return html

def list_to_single_column(items):
    if not items:
        return ""
    return "\n".join([f"- {i}" for i in items])

def chat_fn(question):
    if not question.strip():
        return "Please enter a question."

    data = query_graphrag(question)

    ans = data.get("answer")
    nodes_html = list_to_three_columns(data.get("matched"))
    urls_md = list_to_single_column(data.get("urls"))

    output = f"""
## 🧠 LLM Answer
{ans}

---

## 🔗 Matched Nodes (3 columns)
{nodes_html}

---

## 🌐 URLs
{urls_md}
"""
    return output

with gr.Blocks() as demo:
    gr.Markdown("## **GraphRAG Chat Demo**")

    with gr.Row():
        question_box = gr.Textbox(
            label="Enter your question",
            placeholder="Type something...",
            lines=2
        )

    output_md = gr.Markdown()

    submit_btn = gr.Button("Submit")

    submit_btn.click(chat_fn, inputs=question_box, outputs=output_md)

demo.launch(server_name="0.0.0.0", server_port=7860)
