import streamlit as st
import requests
from datetime import datetime

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Todo List App",
    page_icon="✅",
    layout="centered"
)

st.markdown("""
    <style>
    .todo-item {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 0.5rem;
        background-color: #f0f2f6;
    }
    .todo-completed {
        background-color: #d4edda;
        text-decoration: line-through;
        opacity: 0.7;
    }
    .stButton button {
        width: 100%;
    }
    </style>
""", unsafe_allow_html=True)


def get_all_todos():
    try:
        response = requests.get(f"{API_URL}/todos")
        if response.status_code == 200:
            return response.json()['data']
        return []
    except requests.exceptions.RequestException:
        st.error("Tidak dapat terhubung ke API. Pastikan server Falcon berjalan di http://localhost:8000")
        return []


def create_todo(title, description=""):
    try:
        response = requests.post(
            f"{API_URL}/todos",
            json={"title": title, "description": description}
        )
        return response.status_code == 201
    except requests.exceptions.RequestException:
        return False


def update_todo(todo_id, title=None, description=None, completed=None):
    try:
        data = {}
        if title is not None:
            data['title'] = title
        if description is not None:
            data['description'] = description
        if completed is not None:
            data['completed'] = completed

        response = requests.put(f"{API_URL}/todos/{todo_id}", json=data)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


def delete_todo(todo_id):
    try:
        response = requests.delete(f"{API_URL}/todos/{todo_id}")
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


st.title("Todo List App")
st.markdown("---")

# Form new todo
with st.expander("➕ Tambah Todo Baru", expanded=False):
    with st.form("add_todo_form", clear_on_submit=True):
        new_title = st.text_input("Judul Todo", placeholder="Masukkan judul todo...")
        new_description = st.text_area("Deskripsi (opsional)", placeholder="Tambahkan deskripsi...")
        submit_button = st.form_submit_button("Tambah Todo")

        if submit_button:
            if new_title.strip():
                if create_todo(new_title, new_description):
                    st.success("Todo berhasil ditambahkan!")
                    st.rerun()
                else:
                    st.error("Gagal menambahkan todo")
            else:
                st.warning("Judul todo tidak boleh kosong")

st.markdown("---")

todos = get_all_todos()

# Debug
if todos:
    st.success(f"Berhasil memuat {len(todos)} todo dari API")
else:
    st.info("Belum ada todo atau tidak dapat terhubung ke API")

# Info
if todos:
    total = len(todos)
    completed = len([t for t in todos if t['completed']])
    pending = total - completed

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total", total)
    with col2:
        st.metric("Selesai", completed)
    with col3:
        st.metric("Belum", pending)

    st.markdown("---")

# Filter tabs
tab1, tab2, tab3 = st.tabs(["Semua", "Belum Selesai", "Selesai"])

def display_todos(todos_list, tab_prefix):
    if not todos_list:
        st.info("Tidak ada todo di kategori ini")
        return

    for todo in todos_list:
        with st.container():
            col1, col2, col3 = st.columns([0.1, 0.7, 0.2])

            with col1:
                # Checkbox untuk mark as complete
                is_completed = st.checkbox(
                    "Done",
                    value=todo['completed'],
                    key=f"{tab_prefix}_check_{todo['id']}",
                    label_visibility="collapsed"
                )
                if is_completed != todo['completed']:
                    if update_todo(todo['id'], completed=is_completed):
                        st.rerun()

            with col2:
                # Title & desc
                if todo['completed']:
                    st.markdown(f"~~**{todo['title']}**~~")
                    if todo['description']:
                        st.markdown(f"~~_{todo['description']}_~~")
                else:
                    st.markdown(f"**{todo['title']}**")
                    if todo['description']:
                        st.markdown(f"_{todo['description']}_")

                created = datetime.fromisoformat(todo['created_at']).strftime("%d/%m/%Y %H:%M")
                st.caption(f"Dibuat: {created}")

            with col3:
                # Edit
                if st.button("Edit", key=f"{tab_prefix}_edit_{todo['id']}"):
                    st.session_state[f'editing_{todo["id"]}'] = True

                # Remove
                if st.button("Hapus", key=f"{tab_prefix}_delete_{todo['id']}"):
                    if delete_todo(todo['id']):
                        st.success("Todo berhasil dihapus!")
                        st.rerun()
                    else:
                        st.error("Gagal menghapus todo")

            # Form edit
            if st.session_state.get(f'editing_{todo["id"]}', False):
                with st.form(f"{tab_prefix}_edit_form_{todo['id']}"):
                    edit_title = st.text_input("Judul", value=todo['title'])
                    edit_description = st.text_area("Deskripsi", value=todo['description'])

                    col_save, col_cancel = st.columns(2)
                    with col_save:
                        save_button = st.form_submit_button("Simpan")
                    with col_cancel:
                        cancel_button = st.form_submit_button("Batal")

                    if save_button:
                        if update_todo(todo['id'], title=edit_title, description=edit_description):
                            st.success("Todo berhasil diupdate!")
                            st.session_state[f'editing_{todo["id"]}'] = False
                            st.rerun()
                        else:
                            st.error("Gagal mengupdate todo")

                    if cancel_button:
                        st.session_state[f'editing_{todo["id"]}'] = False
                        st.rerun()

            st.markdown("---")

with tab1:
    display_todos(todos, "tab_all")

with tab2:
    pending_todos = [t for t in todos if not t['completed']]
    display_todos(pending_todos, "tab_pending")

with tab3:
    completed_todos = [t for t in todos if t['completed']]
    display_todos(completed_todos, "tab_completed")

st.markdown("---")
st.caption("Falcon API server berjalan di http://localhost:8000")

if st.checkbox("Auto refresh (5 detik)"):
    import time
    time.sleep(5)
    st.rerun()
