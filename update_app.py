import shutil, sys
from pathlib import Path

app = Path("app.py")
code = app.read_text(encoding="utf-8")
if "# FULL-DATA ASSISTANT" in code:
    sys.exit("app.py is already updated. Nothing changed.")


def swap(old, new):
    global code
    if code.count(old) != 1:
        sys.exit(f"Nothing changed. Could not find this exactly once: {old.strip()!r}")
    code = code.replace(old, new)


# 1. greeting
swap('    if q:\n        paras = open(',
     '    if q.strip().lower().rstrip("!.") in ("hi", "hello", "hey"):\n'
     '        st.write("Hello! Ask me about machine risk, spare parts or work orders.")\n'
     '    elif q:\n'
     '        paras = open(')

# 2. better manual paragraph for machine questions
swap('words = set((q + " " + extra).lower().split())',
     'words = set((extra if len(asked) and extra else q + " " + extra).lower().split())')

# 3. Gemini gets all the data
BLOCK = '''        # FULL-DATA ASSISTANT: any question can be answered when a key is entered
        if key:
            cols = pcols + ["unit_cost", "excess_qty", "days_short",
                            "stockout_alert", "overstocked"]
            totals = (
                f"machines {len(risk)}, high-risk machines {int((risk.priority == 'High').sum())}, "
                f"parts {len(parts)}, need reorder {int((parts.reorder_qty > 0).sum())}, "
                f"urgent reorders {int((parts.urgency == 'High').sum())}, "
                f"stock-out alerts {int(parts.stockout_alert.sum())}, "
                f"overstocked {int(parts.overstocked.sum())}, work orders {len(wo)}, "
                f"reorder cost Rs {int((parts.reorder_qty * parts.unit_cost).sum())}, "
                f"cash in excess stock Rs {int((parts.excess_qty * parts.unit_cost).sum())}")
            data_ctx = (
                scenario_note + "TOTALS: " + totals
                + "\\n\\nMACHINES (highest maintenance priority first):\\n"
                + risk.sort_values("maint_score", ascending=False)
                  .drop(columns=["crit_w"]).to_csv(index=False)
                + "\\nPARTS (highest priority score first):\\n"
                + parts.sort_values("priority_score", ascending=False)[cols].to_csv(index=False)
                + "\\nWORK ORDERS (newest first):\\n"
                + wo.drop(columns=["description"]).to_csv(index=False))
            manual_ctx = "\\n".join(paras)
            prompt = (
                "You are a friendly manufacturing maintenance assistant. For facts about "
                "this plant use only the DATA and MANUAL, and never invent numbers. Use "
                "TOTALS for counts. For long lists give the total and show at most 8. If "
                "a SCENARIO line is present, say the answer reflects it. If the data does "
                "not have the answer, say so. You may answer general maintenance questions "
                "from your own knowledge, but start those with 'General knowledge:'. Keep "
                "it under 150 words.\\n\\n"
                f"DATA:\\n{data_ctx}\\n\\nMANUAL:\\n{manual_ctx}\\n\\nQUESTION: {q}")

'''
swap('        def offline_answer():', BLOCK + '        def offline_answer():')

# 4. small wording fixes
swap('f"{int(r0.breakdowns)} breakdowns on record.")',
     'f"breakdowns on record: {int(r0.breakdowns)}.")')
swap('"Answers use only your model outputs, work orders and maintenance "',
     '"Plant facts come from your model outputs, work orders and maintenance "')

compile(code, "app.py", "exec")
shutil.copy("app.py", "app_backup.py")
app.write_text(code, encoding="utf-8")
print("app.py updated. Old version saved as app_backup.py")
