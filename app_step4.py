import os
import sys
import types
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import analysis
import rag
from tests.check import run_cases

PDF_DIR = os.path.join(ROOT, 'docs', 'pdf')
STAGE_RAG = types.SimpleNamespace(
    load_pdfs=rag.load_pdfs,
    make_chunks=rag.make_chunks,
    build_index=rag.build_index,
    search=rag.search,
)


@st.cache_data
def get_pdf_pages():
    return rag.load_pdfs(PDF_DIR)


@st.cache_data
def get_chunks(pages):
    return rag.make_chunks(pages)


@st.cache_resource
def get_index(cache_key, _chunks):
    return rag.build_index(_chunks)


st.set_page_config(page_title='포켓몬 문서 RAG', layout='wide')
st.title('포켓몬 문서 RAG')

pages = get_pdf_pages()
chunks = get_chunks(pages) if pages else []
index = get_index(tuple(c['id'] for c in chunks), chunks) if chunks else None

tab_chat, tab_docs, tab_test = st.tabs(['채팅 RAG', '문서와 청크', '자체 테스트'])

with tab_chat:
    user_input = st.chat_input('포켓몬에 대해 질문하세요')
    if user_input:
        st.session_state['chat_question'] = user_input

    active_question = st.session_state.get('chat_question')
    if active_question:
        with st.chat_message('user'):
            st.write(active_question)
        if index is None:
            st.info('검색할 문서가 없습니다.')
        else:
            results = rag.search(index, active_question, k=3)
            st.subheader('① 검색한 청크 3개')
            search_rows = [
                {
                    '순위': rank,
                    '출처': f"{r['chunk']['file']} p.{r['chunk']['page']}",
                    '청크 id': r['chunk']['id'],
                    '점수': r['score'],
                    '내용': r['chunk']['text'],
                }
                for rank, r in enumerate(results, start=1)
            ]
            st.dataframe(pd.DataFrame(search_rows), hide_index=True)

with tab_docs:
    if not pages:
        st.info('불러온 PDF 문서가 없습니다.')
    else:
        file_counts = {}
        for p in pages:
            file_counts[p['file']] = file_counts.get(p['file'], 0) + 1

        chunk_counts = {name: 0 for name in file_counts}
        for c in chunks:
            chunk_counts[c['file']] = chunk_counts.get(c['file'], 0) + 1

        summary_rows = [
            {'파일': name, '쪽 수': count, '청크 수': chunk_counts[name]}
            for name, count in file_counts.items()
        ]
        summary_rows.append({'파일': '전체', '쪽 수': len(pages), '청크 수': len(chunks)})
        st.subheader('PDF 별 쪽 · 청크 수')
        st.dataframe(pd.DataFrame(summary_rows), hide_index=True)

        st.subheader('쪽 내용 보기')
        col1, col2 = st.columns([2, 1])
        with col1:
            selected_file = st.selectbox('문서', list(file_counts.keys()))
        file_pages = [p for p in pages if p['file'] == selected_file]
        with col2:
            selected_page = st.selectbox('쪽', [p['page'] for p in file_pages])

        page_text = next(p['text'] for p in file_pages if p['page'] == selected_page)
        st.text_area(
            '추출한 글',
            value=page_text,
            height=250,
            disabled=True,
            key=f'page_text_{selected_file}_{selected_page}',
        )

        st.subheader('고른 쪽의 청크')
        page_chunks = [c for c in chunks if c['file'] == selected_file and c['page'] == selected_page]
        chunk_rows = [
            {'청크 id': c['id'], '글자 수': len(c['text']), '내용': c['text']}
            for c in page_chunks
        ]
        st.dataframe(pd.DataFrame(chunk_rows), hide_index=True)

        n_rows, n_cols = index['matrix'].shape
        st.write(f'색인: 청크 {n_rows}개 × 글자 조각 {n_cols}종')

with tab_test:
    if st.button('자체 테스트 실행'):
        rows = run_cases(STAGE_RAG, analysis, ROOT)
        passed = sum(1 for r in rows if r['ok'])
        st.subheader(f'{passed}/{len(rows)} 통과')

        table_rows = [
            {
                '번호': r['no'],
                '단계': r['stage'],
                '확인하는 것': r['what'],
                '실제 결과': r['got'],
                '판정': '통과' if r['ok'] else '실패',
            }
            for r in rows
        ]
        st.dataframe(pd.DataFrame(table_rows), hide_index=True)
