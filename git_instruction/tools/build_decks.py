# -*- coding: utf-8 -*-
"""세 deck을 다시 만든다: python tools/build_decks.py (어디서 실행해도 됨)

장표 내용은 deck_*.py 에 직접 적혀 있다. 고친 뒤 이 스크립트를 돌리고
check_deck.py 로 validate 결과와 화면을 확인한다.
"""
import deck_advanced
import deck_agents
import deck_beginner
import deck_intermediate

for m in (deck_beginner, deck_intermediate, deck_advanced, deck_agents):
    m.build()
