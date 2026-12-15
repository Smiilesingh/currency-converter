from langchain.tools import tool
from langchain_core.messages import HumanMessage,ToolMessage
from dotenv import load_dotenv
from langchain_groq import ChatGroq

import os
import requests
import json


load_dotenv()

API_KEY = os.getenv("EXCHANGE_RATE_API_KEY")

messages =[]


@tool
def get_conversion(base_currency: str, target_currency: str) -> float:
    """
        This function the currency conversion factor between a given base currency and target currency
    """
    url = f"https://v6.exchangerate-api.com/v6/{API_KEY}/pair/{base_currency}/{target_currency}"

    response =requests.get(url)

    data = response.json()

    return data["conversion_rate"]

# print(get_conversion.invoke({'base_currency':'USD','target_currency':'INR'}))

@tool
def convert(base_currency_value: int , conversion_rate: float) -> float:
    """ given a currency rate this function calculates the target currency value from a given base cuurency value"""

    return base_currency_value*conversion_rate


# print(convert.invoke({
#     'base_currency_value':10 ,
#      'conversion_rate':92.2396
# }))


# User se input lena
amount = float(input("Enter amount: "))

base_currency = input("Enter base currency (e.g. USD): ").upper()

target_currency = input("Enter target currency (e.g. INR): ").upper()


llm = ChatGroq(
    model="openai/gpt-oss-120b"
)

llm_with_tools = llm.bind_tools([get_conversion,convert])

# messages = [HumanMessage('What is the conversion factor USD and INR , and based on that can you convert 10 usd to inr')]
messages = [
    HumanMessage(
        content=f"""
        Convert {amount} {base_currency} into {target_currency}.
        First get the conversion rate, then calculate the converted amount.
        """
    )
]


ai_message = llm_with_tools.invoke(messages)

messages.append(ai_message)

# print(ai_message.tool_calls)

for tool_call in ai_message.tool_calls:
    #execute the 1st tool and get the calue of conversion rate
    if tool_call['name'] =='get_conversion':
        tool_message1 = get_conversion.invoke(tool_call['args'])

        messages.append(
            ToolMessage(
                content=str(tool_message1),
                tool_call_id=tool_call['id']
                )
        )




# print(tool_message2)

ai_message2 = llm_with_tools.invoke(messages)

# print(ai_message2.tool_calls)



messages.append(ai_message2)

for tool_call in ai_message2.tool_calls:

    if tool_call['name'] == 'convert':

        tool_message2 = convert.invoke(tool_call['args'])

        messages.append(
            ToolMessage(
                content=str(tool_message2),
                tool_call_id=tool_call['id']
            )
        )

# print("Converted Amount:", tool_message2)

ai_message3 = llm_with_tools.invoke(messages)

print(ai_message3.content)

 
# print(messages)
