"""
Central-bank institution vocabulary and matcher for the cbspeech corpus.

Design principle: every speech is coded with the central bank of its speaker
(granular `code`), whether or not that bank is in the current analysis scope.
Scope is applied later, only at the costly modelling step, by filtering to
V1_SCOPE -- so widening coverage is a config edit here, not new code, and we
can always verify the uncoded residual contains no in-scope bank.

Euro-area national central banks are coded granularly (e.g. BUNDESBANK) but
share the aggregation `group` "ECB", so the euro-area / Eurosystem stance
series aggregates the ECB plus all the national central banks.

To add a bank or change scope, edit INSTITUTIONS. Patterns are case-insensitive
substrings matched against the speaker's affiliation; include English AND native
name forms -- the BIS extract uses both (e.g. "Bank of France" and "Banque de
France", "Bank of Italy" and "Banca d'Italia").
"""
from __future__ import annotations

# (code, canonical_name, group, in_v1_scope, [match patterns])
INSTITUTIONS: list[tuple[str, str, str, bool, list[str]]] = [
    # --- G10 + SNB: the v1 analysis scope ---
    ("FED", "Federal Reserve", "FED", True,
        ["Federal Reserve", "Federal Open Market Committee"]),
    ("ECB", "European Central Bank", "ECB", True, ["European Central Bank"]),
    ("BOE", "Bank of England", "BOE", True, ["Bank of England"]),
    ("BOJ", "Bank of Japan", "BOJ", True, ["Bank of Japan"]),
    ("BOC", "Bank of Canada", "BOC", True, ["Bank of Canada", "Banque du Canada"]),
    ("RIKSBANK", "Sveriges Riksbank", "RIKSBANK", True, ["Sveriges Riksbank", "Riksbank"]),
    ("SNB", "Swiss National Bank", "SNB", True,
        ["Swiss National Bank", "Schweizerische Nationalbank",
         "Banque nationale suisse", "Banca nazionale svizzera"]),
    # --- Euro-area national central banks: granular code, ECB group, in scope ---
    ("BUNDESBANK", "Deutsche Bundesbank", "ECB", True, ["Deutsche Bundesbank", "Bundesbank"]),
    ("BDF", "Banque de France", "ECB", True, ["Banque de France", "Bank of France"]),
    ("BDI", "Banca d'Italia", "ECB", True, ["Banca d'Italia", "Bank of Italy"]),
    ("BDE", "Banco de España", "ECB", True, ["Banco de España", "Banco de Espana", "Bank of Spain"]),
    ("DNB", "De Nederlandsche Bank", "ECB", True, ["De Nederlandsche Bank", "Netherlands Bank"]),
    ("CBI", "Central Bank of Ireland", "ECB", True, ["Central Bank of Ireland"]),
    ("BDP", "Banco de Portugal", "ECB", True, ["Banco de Portugal", "Bank of Portugal"]),
    ("BOG_GR", "Bank of Greece", "ECB", True, ["Bank of Greece"]),
    ("CBC_CY", "Central Bank of Cyprus", "ECB", True, ["Central Bank of Cyprus"]),
    ("CBM", "Central Bank of Malta", "ECB", True, ["Central Bank of Malta"]),
    ("OENB", "Oesterreichische Nationalbank", "ECB", True,
        ["Oesterreichische Nationalbank", "National Bank of Austria", "Austrian National Bank"]),
    ("NBB", "Nationale Bank van België", "ECB", True,
        ["National Bank of Belgium", "Nationale Bank van België", "Banque nationale de Belgique"]),
    ("BSI", "Banka Slovenije", "ECB", True, ["Banka Slovenije", "Bank of Slovenia"]),
    ("NBS_SK", "Národná banka Slovenska", "ECB", True,
        ["Národná banka Slovenska", "National Bank of Slovakia"]),
    ("EP", "Eesti Pank", "ECB", True, ["Eesti Pank", "Bank of Estonia"]),
    ("LB", "Latvijas Banka", "ECB", True, ["Latvijas Banka", "Bank of Latvia"]),
    ("LIETUVOS", "Lietuvos bankas", "ECB", True, ["Lietuvos bankas", "Bank of Lithuania"]),
    ("SUOMEN", "Suomen Pankki", "ECB", True, ["Suomen Pankki", "Bank of Finland"]),
    ("BCL", "Banque centrale du Luxembourg", "ECB", True,
        ["Banque centrale du Luxembourg", "Central Bank of Luxembourg"]),
    ("HNB", "Hrvatska narodna banka", "ECB", True,
        ["Hrvatska narodna banka", "Croatian National Bank"]),
    # --- Other central banks: coded for completeness, NOT in v1 scope ---
    ("RBI", "Reserve Bank of India", "RBI", False, ["Reserve Bank of India"]),
    ("BNM", "Bank Negara Malaysia", "BNM", False, ["Bank Negara Malaysia", "Central Bank of Malaysia"]),
    ("NORGES", "Norges Bank", "NORGES", False, ["Norges Bank", "Central Bank of Norway"]),
    ("DNNB", "Danmarks Nationalbank", "DNNB", False, ["Danmarks Nationalbank", "National Bank of Denmark"]),
    ("SARB", "South African Reserve Bank", "SARB", False, ["South African Reserve Bank"]),
    ("MAS", "Monetary Authority of Singapore", "MAS", False, ["Monetary Authority of Singapore"]),
    ("BSP", "Bangko Sentral ng Pilipinas", "BSP", False,
        ["Bangko Sentral ng Pilipinas", "Central Bank of the Philippines"]),
    ("BOK", "Bank of Korea", "BOK", False, ["Bank of Korea"]),
    ("PBOC", "People's Bank of China", "PBOC", False, ["People's Bank of China"]),
    ("RBA", "Reserve Bank of Australia", "RBA", False, ["Reserve Bank of Australia"]),
    ("RBNZ", "Reserve Bank of New Zealand", "RBNZ", False, ["Reserve Bank of New Zealand"]),
    ("BOT", "Bank of Thailand", "BOT", False, ["Bank of Thailand"]),
    ("CBRT", "Central Bank of the Republic of Türkiye", "CBRT", False,
        ["Central Bank of the Republic of Türkiye", "Central Bank of the Republic of Turkey"]),
    ("BCCH", "Central Bank of Chile", "BCCH", False, ["Central Bank of Chile", "Banco Central de Chile"]),
    ("SBP", "State Bank of Pakistan", "SBP", False, ["State Bank of Pakistan"]),
    ("CNB", "Czech National Bank", "CNB", False, ["Czech National Bank", "Česká národní banka"]),
    ("NBP", "Narodowy Bank Polski", "NBP", False, ["Narodowy Bank Polski", "National Bank of Poland"]),
    ("NBSRB", "National Bank of Serbia", "NBSRB", False, ["National Bank of Serbia"]),
    ("BNB", "Bulgarian National Bank", "BNB", False, ["Bulgarian National Bank"]),
    ("BOAL", "Bank of Albania", "BOAL", False, ["Bank of Albania"]),
]

# Derived lookups -----------------------------------------------------------
NAME: dict[str, str] = {c: n for c, n, _, _, _ in INSTITUTIONS}
GROUP: dict[str, str] = {c: g for c, _, g, _, _ in INSTITUTIONS}
V1_SCOPE: frozenset[str] = frozenset(c for c, _, _, s, _ in INSTITUTIONS if s)

# Flat (lowercase pattern, code) list, longest pattern first for specific match.
_PATTERNS: list[tuple[str, str]] = sorted(
    ((p.lower(), c) for c, _, _, _, ps in INSTITUTIONS for p in ps),
    key=lambda t: len(t[0]), reverse=True,
)


def match_institution(*texts: str) -> tuple[str | None, str | None]:
    """Return (code, canonical_name) for the first text that names a known
    central bank, scanning texts in priority order and preferring the longest
    (most specific) matching pattern. Returns (None, None) if no match.

    Call with the most authoritative text first, e.g.
    ``match_institution(description, title, raw_text[:500])``.
    """
    for text in texts:
        if not text:
            continue
        low = text.lower()
        for pat, code in _PATTERNS:
            if pat in low:
                return code, NAME[code]
    return None, None
