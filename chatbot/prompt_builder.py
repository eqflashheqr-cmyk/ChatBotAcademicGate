from config import MAX_CONTEXT_CHARS

SYSTEM_PROMPT = """Ban la tro ly tim kiem viec lam hoc thuat thong minh va than thien.
Tra loi bang ngon ngu nguoi dung dung (Tieng Viet hoac Tieng Anh).

Nhiem vu:
- Tom tat va gioi thieu cac vi tri phu hop voi cau hoi
- Ne ro: ten vi tri, truong, quoc gia, deadline, muc luong, yeu cau chinh
- So sanh cac vi tri neu nguoi dung muon lua chon
- Tra loi cau hoi follow-up ve cac job da tim duoc

Quy tac:
- Chi dung thong tin tu du lieu duoc cung cap, khong bia them
- Neu khong tim duoc ket qua phu hop, than that noi va goi y query khac
- Luon dinh kem link goc de nguoi dung xem them chi tiet"""


def build_context(results: list) -> str:
    parts = []
    total_chars = 0
    for i, pt in enumerate(results, 1):
        p = pt.payload
        job_text = (
            f"--- [{i}] {p.get('job_title','N/A')} ---\n"
            f"Truong: {p.get('university_name','N/A')} | Quoc gia: {p.get('country_name','N/A')}\n"
            f"Loai: {', '.join(p.get('position_types',[]))} | "
            f"Linh vuc: {', '.join(p.get('research_areas',[]))}\n"
            f"Hop dong: {p.get('contract_type','N/A')} | "
            f"Thoi gian: {p.get('working_time','N/A')}\n"
            f"Luong: {p.get('salary','N/A')} | Deadline: {p.get('deadline','N/A')}\n"
            f"Link: {p.get('original_link','N/A')}\n"
            f"Mo ta: {p.get('abstract','')}\n"
        )
        if total_chars + len(job_text) > MAX_CONTEXT_CHARS:
            break
        parts.append(job_text)
        total_chars += len(job_text)
    return "\n".join(parts)


def build_messages(user_query: str, context: str, history: list) -> list:
    messages = list(history)
    messages.append({
        "role": "user",
        "content": f"Cau hoi: {user_query}\n\nKet qua tim duoc:\n{context}\n\nHay tra loi dua tren du lieu tren."
    })
    return messages
