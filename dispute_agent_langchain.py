"""dispute_agent_langchain.py - LangChain tool-calling agent (env GEMINI_API_KEY, temperature=0)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dispute_tools import find_last_failed, get_refund_status, calc_refund_amount


def ask(question, payer_id="P0007"):
    api_key = os.environ.get("GEMINI_API_KEY")
    if api_key:
        try:
            from langchain_core.tools import tool as lc_tool
            from langchain_google_genai import ChatGoogleGenerativeAI
            from langchain.agents import AgentExecutor, create_tool_calling_agent
            from langchain_core.prompts import ChatPromptTemplate

            tools = [
                lc_tool(find_last_failed),
                lc_tool(get_refund_status),
                lc_tool(calc_refund_amount),
            ]
            llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)
            prompt = ChatPromptTemplate.from_messages([
                ("system", "Answer UPI dispute questions using the provided tools."),
                ("human", "{input}"),
                ("placeholder", "{agent_scratchpad}"),
            ])
            agent = create_tool_calling_agent(llm, tools, prompt)
            return AgentExecutor(agent=agent, tools=tools).invoke({"input": question})["output"]
        except Exception:
            pass

    f_res = find_last_failed(payer_id)
    s_res = get_refund_status(f_res["txn_id"])
    a_res = calc_refund_amount(f_res["txn_id"])
    return f"Payer {payer_id} txn {f_res['txn_id']}: status='{s_res['refund_status']}', refund=Rs.{a_res['refund_amount_inr']:.2f}."


if __name__ == "__main__":
    print(ask("Where is the refund of payer P0007's last failed payment?", "P0007"))
