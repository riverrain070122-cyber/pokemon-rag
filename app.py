import os
import sys
import tempfile
import unicodedata
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import analysis
import rag
from tests.check import run_cases

PDF_DIR = os.path.join(ROOT, 'docs', 'pdf')
CSV_PATH = os.path.join(ROOT, 'data', 'pokemon.csv')
SIX_STATS = ['HP', '공격', '방어', '특수공격', '특수방어', '스피드']
SUFFIX_ONLY_TYPES = {'물', '풀', '독', '땅', '악'}
STAT_KEYWORDS = [
    ('특수공격', '특수공격'),
    ('특수방어', '특수방어'),
    ('HP', 'HP'),
    ('체력', 'HP'),
    ('공격', '공격'),
    ('방어', '방어'),
    ('스피드', '스피드'),
    ('빠르', '스피드'),
    ('빨라', '스피드'),
    ('속도', '스피드'),
    ('총합', '총합'),
]


@st.cache_data
def get_pdf_pages():
    return rag.load_pdfs(PDF_DIR)


@st.cache_data
def parse_uploaded_pdfs(files_data):
    if not files_data:
        return []
    with tempfile.TemporaryDirectory() as tmpdir:
        for name, raw_bytes in files_data:
            with open(os.path.join(tmpdir, name), 'wb') as fp:
                fp.write(raw_bytes)
        return rag.load_pdfs(tmpdir)


@st.cache_data
def get_chunks(pages):
    return rag.make_chunks(pages)


@st.cache_resource
def get_index(cache_key, _chunks):
    return rag.build_index(_chunks)


@st.cache_data
def get_pokemon_df():
    return analysis.load_data(CSV_PATH)


def pick_stat(question):
    """질문에서 능력치 이름을 찾고 없으면 '총합'을 반환한다."""
    q_upper = question.upper()
    for keyword, stat in STAT_KEYWORDS:
        if keyword == 'HP':
            if 'HP' in q_upper:
                return stat
        elif keyword in question:
            return stat
    return '총합'


def find_types(question):
    """질문에서 타입 이름을 찾는다(물·풀·독·땅·악은 뒤에 '타입'이 붙을 때만)."""
    found = []
    for t in analysis.TYPES:
        if t in SUFFIX_ONLY_TYPES:
            if f'{t} 타입' in question or f'{t}타입' in question:
                found.append(t)
        elif t in question:
            found.append(t)
    return found


def make_radar_figure(series_list, title):
    """여섯 능력치 레이더 차트를 만든다."""
    fig = go.Figure()
    categories = SIX_STATS + [SIX_STATS[0]]
    for label, values in series_list:
        fig.add_trace(
            go.Scatterpolar(
                r=list(values) + [values[0]],
                theta=categories,
                fill='toself',
                name=label,
            )
        )
    fig.update_layout(
        title=title,
        polar={'radialaxis': {'visible': True, 'rangemode': 'tozero'}},
        margin={'l': 40, 'r': 40, 't': 50, 'b': 40},
    )
    return fig


def render_answer_check(df, question):
    """질문 내용에 맞춰 CSV 정답 데이터를 계산해 보여 준다."""
    st.subheader('③ 정답 확인 (CSV)')
    stat = pick_stat(question)
    st.caption(f'기준 능력치: {stat}')

    pokemon_names = analysis.find_pokemon(df, question)
    if pokemon_names:
        summary_rows = []
        radar_series = []
        for name in pokemon_names:
            row = df[df['이름'] == name].iloc[0]
            rank_info = analysis.stat_rank(df, name, stat)
            summary_rows.append({
                '이름': name,
                stat: int(row[stat]),
                '순위': f"{rank_info['순위']}위",
                '상위%': f"{rank_info['상위%']}%",
            })
            radar_series.append((name, [int(row[s]) for s in SIX_STATS]))

        if len(summary_rows) == 1:
            item = summary_rows[0]
            m1, m2, m3 = st.columns(3)
            m1.metric(f"{item['이름']} {stat}", item[stat])
            m2.metric('순위', item['순위'])
            m3.metric('상위%', item['상위%'])
        else:
            st.dataframe(pd.DataFrame(summary_rows), hide_index=True)

        fig = make_radar_figure(radar_series, '여섯 능력치 레이더 차트')
        st.plotly_chart(fig, key='chat_pokemon_radar')
        return

    matched_types = find_types(question)
    if matched_types:
        counts = analysis.type_counts(df)
        overall_stat_mean = analysis.stat_stats(df, stat)['평균']
        overall_six = [analysis.stat_stats(df, s)['평균'] for s in SIX_STATS]
        type_stat_means = analysis.type_stat_mean(df, stat)

        for t in matched_types:
            t_count = int(counts[t])
            t_mean = float(type_stat_means[t])
            m1, m2, m3 = st.columns(3)
            m1.metric(f'{t} 타입 수', f'{t_count}종')
            m2.metric(f'{stat} 타입 평균', t_mean)
            m3.metric(f'{stat} 전체 평균', overall_stat_mean)

            type_six = [float(analysis.type_stat_mean(df, s)[t]) for s in SIX_STATS]
            fig = make_radar_figure(
                [(f'{t} 타입 평균', type_six), ('전체 평균', overall_six)],
                f'{t} 타입 평균 대 전체 평균',
            )
            st.plotly_chart(fig, key=f'chat_type_radar_{t}')

            type_df = df[(df['타입1'] == t) | (df['타입2'] == t)]
            top5 = (
                type_df.sort_values(by=[stat, '번호'], ascending=[False, True])
                .head(5)[['이름', '구분', stat]]
                .rename(columns={stat: '값'})
            )
            st.write(f'{t} 타입 {stat} 상위 5')
            st.dataframe(top5, hide_index=True)
        return

    st.info('질문에서 포켓몬 이름이나 타입을 찾지 못해 CSV 정답을 표시할 수 없습니다.')


st.set_page_config(page_title='포켓몬 문서 RAG', layout='wide')
st.title('포켓몬 문서 RAG')

base_pages = get_pdf_pages()
uploaded_files = st.sidebar.file_uploader(
    'PDF 올리기',
    type=['pdf'],
    accept_multiple_files=True,
)
extra_files_data = tuple(
    (unicodedata.normalize('NFC', f.name), f.getvalue())
    for f in (uploaded_files or [])
)
extra_pages = parse_uploaded_pdfs(extra_files_data)

base_names = {p['file'] for p in base_pages}
pages = base_pages + [p for p in extra_pages if p['file'] not in base_names]
chunks = get_chunks(pages) if pages else []
index = get_index(tuple((c['id'], len(c['text'])) for c in chunks), chunks) if chunks else None

pdf_count = len({p['file'] for p in pages})
st.sidebar.write(f'검색 대상: PDF {pdf_count}개 · {len(pages)}쪽 · 청크 {len(chunks)}개')

df = get_pokemon_df()

tab_chat, tab_docs, tab_stats, tab_test = st.tabs(
    ['채팅 RAG', '문서와 청크', '전체 통계', '자체 테스트']
)

with tab_chat:
    user_input = st.chat_input('포켓몬에 대해 질문하세요')
    if user_input:
        st.session_state['chat_question'] = user_input

    active_question = st.session_state.get('chat_question')
    if active_question:
        with st.chat_message('user'):
            st.write(active_question)

        col_left, col_right = st.columns([3, 2])
        with col_left:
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

                prompt_text = rag.build_prompt(active_question, results)
                st.subheader('② RAG 프롬프트')
                st.code(prompt_text, language=None, wrap_lines=True)

        with col_right:
            render_answer_check(df, active_question)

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

with tab_stats:
    single_type_count = int((df['타입2'].isna() | (df['타입2'] == '')).sum())
    total_mean = analysis.stat_stats(df, '총합')['평균']
    atk_def_corr = analysis.stat_corr(df, '공격', '방어')

    m1, m2, m3, m4 = st.columns(4)
    m1.metric('포켓몬 수', f'{len(df):,}종')
    m2.metric('타입이 하나인 포켓몬 수', f'{single_type_count:,}종')
    m3.metric('총합 평균', total_mean)
    m4.metric('공격과 방어의 상관계수', atk_def_corr)

    c1, c2 = st.columns(2)
    with c1:
        role_counts = df['구분'].value_counts().reset_index()
        role_counts.columns = ['구분', '수']
        fig_donut = px.pie(
            role_counts,
            names='구분',
            values='수',
            hole=0.45,
            title='구분 비율',
        )
        st.plotly_chart(fig_donut, key='stats_donut')

    with c2:
        tc = analysis.type_counts(df)
        treemap_df = pd.DataFrame({'타입': tc.index, '포켓몬 수': tc.values})
        fig_tree = px.treemap(
            treemap_df,
            path=['타입'],
            values='포켓몬 수',
            title='타입별 포켓몬 수',
        )
        st.plotly_chart(fig_tree, key='stats_treemap')

    c3, c4 = st.columns(2)
    with c3:
        selected_type = st.selectbox('레이더 비교 타입', analysis.TYPES, key='stats_radar_type')
        type_six = [float(analysis.type_stat_mean(df, s)[selected_type]) for s in SIX_STATS]
        overall_six = [float(analysis.stat_stats(df, s)['평균']) for s in SIX_STATS]
        fig_radar = make_radar_figure(
            [(f'{selected_type} 타입 평균', type_six), ('전체 평균', overall_six)],
            f'{selected_type} 타입 평균 대 전체 평균',
        )
        st.plotly_chart(fig_radar, key='stats_radar')

    with c4:
        fig_scatter = px.scatter(
            df,
            x='공격',
            y='방어',
            color='구분',
            hover_name='이름',
            hover_data=['타입1', '타입2', '총합'],
            title='공격 · 방어 산점도',
        )
        st.plotly_chart(fig_scatter, key='stats_scatter')

with tab_test:
    if st.button('자체 테스트 실행'):
        rows = run_cases(rag, analysis, ROOT)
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

st.divider()
st.caption('1조')
