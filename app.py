import os

import requests
import streamlit as st
from dotenv import load_dotenv
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_groq import ChatGroq

load_dotenv()

API_KEY = os.getenv("EXCHANGE_RATE_API_KEY")

CURRENCIES = [
    "USD", "INR", "EUR", "GBP", "JPY", "AUD", "CAD", "CHF", "CNY", "SGD",
    "AED", "SAR", "NZD", "ZAR", "RUB", "BRL", "MXN", "KRW", "HKD", "SEK",
    "NOK", "DKK", "THB", "MYR", "IDR", "PKR", "BDT", "LKR", "NPR", "TRY",
]


# ----------------------------------------------------------------------------
# Tools (same as your original code)
# ----------------------------------------------------------------------------
@tool
def get_conversion(base_currency: str, target_currency: str) -> float:
    """
    This function gets the currency conversion factor between a given base currency and target currency
    """
    url = f"https://v6.exchangerate-api.com/v6/{API_KEY}/pair/{base_currency}/{target_currency}"
    response = requests.get(url, timeout=15)
    data = response.json()
    return data["conversion_rate"]


@tool
def convert(base_currency_value: float, conversion_rate: float) -> float:
    """Given a currency rate this function calculates the target currency value from a given base currency value"""
    return base_currency_value * conversion_rate


TOOLS = {"get_conversion": get_conversion, "convert": convert}


# ----------------------------------------------------------------------------
# LLM agent loop
# ----------------------------------------------------------------------------
def run_conversion(amount: float, base: str, target: str) -> dict:
    llm = ChatGroq(model="openai/gpt-oss-120b")
    llm_with_tools = llm.bind_tools(list(TOOLS.values()))

    messages = [
        HumanMessage(
            content=f"""
            Convert {amount} {base} into {target}.
            First get the conversion rate, then calculate the converted amount.
            """
        )
    ]

    rate = None
    converted = None

    # Keep calling the model until it stops asking for tools (max 5 rounds)
    for _ in range(5):
        ai_message = llm_with_tools.invoke(messages)
        messages.append(ai_message)

        if not ai_message.tool_calls:
            break

        for tool_call in ai_message.tool_calls:
            result = TOOLS[tool_call["name"]].invoke(tool_call["args"])
            if tool_call["name"] == "get_conversion":
                rate = float(result)
            elif tool_call["name"] == "convert":
                converted = float(result)
            messages.append(
                ToolMessage(content=str(result), tool_call_id=tool_call["id"])
            )

    # Safety net in case the model skipped a tool
    if rate is None:
        rate = float(get_conversion.invoke(
            {"base_currency": base, "target_currency": target}))
    if converted is None:
        converted = amount * rate

    return {
        "amount": amount,
        "base": base,
        "target": target,
        "rate": rate,
        "converted": converted,
        "llm_text": ai_message.content,
    }


def fmt(num: float) -> str:
    """Format numbers like the screenshot: no trailing zeros, up to 4 decimals."""
    return f"{num:,.4f}".rstrip("0").rstrip(".")


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Currency Converter", page_icon="💱", layout="centered")

st.markdown(
    """
    <style>
    .stApp { background: #f6f9ff; }
    .block-container {
        max-width: 860px;
        padding: 2.2rem 2.5rem 2.5rem 2.5rem;
        margin-top: 2rem;
        background: #ffffff;
        border-radius: 26px;
        box-shadow: 0 10px 40px rgba(30, 64, 175, 0.08);
    }
    header[data-testid="stHeader"] { background: transparent; }
    #MainMenu, footer { visibility: hidden; }

    .cc-header { display: flex; align-items: center; gap: 28px; }
    .cc-title { font-size: 2.6rem; font-weight: 800; color: #0b1220; line-height: 1.1; margin: 0; }
    .cc-sub { font-size: 1.05rem; color: #4b5563; margin-top: 8px; }
    .cc-divider { border: none; border-top: 1px solid #e5e9f2; margin: 1.6rem 0 1.2rem 0; }

    /* labels */
    label p { font-weight: 600 !important; color: #0b1220 !important; font-size: 1.05rem !important; }

    /* inputs */
    div[data-baseweb="input"], div[data-baseweb="select"] > div {
        border-radius: 12px !important;
        border: 1.5px solid #e1e6f0 !important;
        background: #ffffff !important;
        min-height: 54px;
    }
    div[data-baseweb="input"] input, div[data-baseweb="select"] div { font-size: 1.15rem; }

    /* hide the "Press Enter to apply" hint inside the number input */
    div[data-testid="InputInstructions"] { display: none !important; }

    /* primary button */
    div.stButton > button {
        width: 100%;
        height: 58px;
        background: #2b6fe6;
        color: #ffffff;
        font-size: 1.2rem;
        font-weight: 600;
        border: none;
        border-radius: 14px;
        box-shadow: 0 4px 14px rgba(43, 111, 230, 0.25);
    }
    div.stButton > button:hover { background: #1f5fd0; color: #ffffff; border: none; }
    div.stButton > button:focus { color: #ffffff; box-shadow: 0 0 0 3px rgba(43,111,230,0.25); }

    /* result card */
    .cc-result {
        margin-top: 1.4rem;
        padding: 1.3rem 1.6rem 1.4rem 1.6rem;
        background: #eaf1fd;
        border: 1.5px solid #c9dcf7;
        border-radius: 16px;
    }
    .cc-result-head { display: flex; align-items: center; gap: 12px; color: #1e3a6e; font-size: 1.25rem; font-weight: 600; }
    .cc-check {
        width: 32px; height: 32px; border-radius: 50%; background: #22b45a;
        display: inline-flex; align-items: center; justify-content: center;
    }
    .cc-big { font-size: 2.6rem; font-weight: 800; color: #0a1a40; margin: 0.8rem 0 0.2rem 0; }
    .cc-rate { color: #2d4a80; font-size: 1.05rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

LOGO_SVG = """
<svg width="200" height="160" viewBox="0 0 200 160" xmlns="http://www.w3.org/2000/svg">
  <path d="M45 28 Q80 0 115 25" stroke="#4a90f0" stroke-width="5" fill="none" stroke-linecap="round"/>
  <polygon points="118,14 120,32 104,28" fill="#4a90f0"/>
  <path d="M155 135 Q120 160 85 135" stroke="#4a90f0" stroke-width="5" fill="none" stroke-linecap="round"/>
  <polygon points="82,146 80,128 96,132" fill="#4a90f0"/>
  <circle cx="62" cy="80" r="46" fill="#1f6fe0"/>
  <text x="62" y="98" font-size="56" font-weight="800" fill="#ffffff" text-anchor="middle" font-family="Arial">$</text>
  <circle cx="132" cy="78" r="44" fill="#fbbf24"/>
  <text x="132" y="96" font-size="54" font-weight="800" fill="#3b2a05" text-anchor="middle" font-family="Arial">₹</text>
</svg>
"""

st.markdown(
    f"""
    <div class="cc-header">
        <div>{LOGO_SVG}</div>
        <div>
            <p class="cc-title">Currency Converter</p>
            <p class="cc-sub">Convert any currency to another using real-time exchange rates</p>
        </div>
    </div>
    <hr class="cc-divider">
    """,
    unsafe_allow_html=True,
)

col1, col2, col3 = st.columns([1, 1, 1.05])
with col1:
    amount = st.number_input("Amount", min_value=0.0, value=10.0, step=1.0, format="%g")
with col2:
    base_currency = st.selectbox("From Currency", CURRENCIES, index=CURRENCIES.index("USD"))
with col3:
    target_currency = st.selectbox("To Currency", CURRENCIES, index=CURRENCIES.index("INR"))

if st.button("⇄  Convert Currency", use_container_width=True):
    if not API_KEY:
        st.error("EXCHANGE_RATE_API_KEY is missing. Add it to your .env file.")
    elif base_currency == target_currency:
        st.warning("Please choose two different currencies.")
    else:
        with st.spinner("Fetching live rate..."):
            try:
                st.session_state["result"] = run_conversion(
                    amount, base_currency, target_currency
                )
            except Exception as e:
                st.session_state.pop("result", None)
                st.error(f"Something went wrong: {e}")

res = st.session_state.get("result")
if res:
    st.markdown(
        f"""
        <div class="cc-result">
            <div class="cc-result-head">
                <span class="cc-check">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#fff"
                         stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round">
                        <polyline points="5 13 10 18 19 7"/>
                    </svg>
                </span>
                Conversion Result
            </div>
            <div class="cc-big">{fmt(res['amount'])} {res['base']} = {fmt(res['converted'])} {res['target']}</div>
            <div class="cc-rate">Exchange Rate: 1 {res['base']} = {res['rate']:g} {res['target']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )