import argparse
from pathlib import Path

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder


def find_skills_column(df: pd.DataFrame) -> str:
	"""Find the skills column with case-insensitive matching."""
	normalized = {str(c).strip().lower(): c for c in df.columns}
	for candidate in ["skills", "skill", "concat skills"]:
		if candidate in normalized:
			return normalized[candidate]
	raise ValueError(
		"Could not find a Skills column. Expected one of: Skills, skill, concat skills."
	)


def parse_transactions(series: pd.Series) -> list[list[str]]:
	"""Parse comma-separated skills into clean token lists per row."""
	transactions: list[list[str]] = []
	for value in series.fillna(""):
		raw = str(value).strip()
		if not raw:
			continue
		items = [item.strip() for item in raw.split(",") if item.strip()]
		unique_items = sorted(set(items))
		if unique_items:
			transactions.append(unique_items)
	return transactions


def build_basket(transactions: list[list[str]]) -> pd.DataFrame:
	"""Create one-hot basket matrix using TransactionEncoder."""
	if not transactions:
		return pd.DataFrame()

	te = TransactionEncoder()
	te_array = te.fit(transactions).transform(transactions)
	return pd.DataFrame(te_array, columns=te.columns_)


def normalize_rules(rules: pd.DataFrame, n_transactions: int) -> pd.DataFrame:
	"""Format mlxtend rule output with readable antecedent/consequent and count."""
	if rules.empty:
		return pd.DataFrame(
			columns=["antecedent", "consequent", "support", "confidence", "lift", "count"]
		)

	out = rules.copy()
	out["antecedent"] = out["antecedents"].apply(lambda s: ", ".join(sorted(list(s))))
	out["consequent"] = out["consequents"].apply(lambda s: ", ".join(sorted(list(s))))
	out["count"] = (out["support"] * n_transactions).round().astype(int)
	return (
		out[["antecedent", "consequent", "support", "confidence", "lift", "count"]]
		.sort_values(["lift", "confidence", "support"], ascending=False)
		.reset_index(drop=True)
	)


def build_item_support(basket: pd.DataFrame) -> pd.DataFrame:
	n = len(basket)
	if n == 0 or basket.shape[1] == 0:
		return pd.DataFrame(columns=["item", "support", "count"])

	counts = basket.sum(axis=0)
	support = counts / n
	out = pd.DataFrame({"item": counts.index, "support": support.values, "count": counts.values})
	return out.sort_values(["support", "count"], ascending=False).reset_index(drop=True)


def main() -> None:
	parser = argparse.ArgumentParser(
		description="Run pandas-based association analysis from Skills-like column in Excel."
	)
	parser.add_argument(
		"--input",
		default="FY2026 Members Skill Set Evaluation_Ver1.0.xlsx",
		help="Excel file path",
	)
	parser.add_argument(
		"--sheet",
		default="Project Members",
		help="Sheet name to read",
	)
	parser.add_argument(
		"--min-support",
		type=float,
		default=0.05,
		help="Minimum support threshold for apriori (0-1)",
	)
	parser.add_argument(
		"--min-confidence",
		type=float,
		default=0.2,
		help="Minimum rule confidence threshold (0-1)",
	)
	parser.add_argument(
		"--max-len",
		type=int,
		default=4,
		help="Maximum itemset size for apriori",
	)
	parser.add_argument(
		"--metric",
		default="confidence",
		help="Rule metric for association_rules, e.g. confidence, lift, support",
	)
	parser.add_argument(
		"--out-rules",
		default="association_rules.csv",
		help="Output CSV for rules",
	)
	parser.add_argument(
		"--out-items",
		default="item_support.csv",
		help="Output CSV for item support",
	)
	parser.add_argument(
		"--out-itemsets",
		default="frequent_itemsets.csv",
		help="Output CSV for frequent itemsets",
	)
	args = parser.parse_args()

	input_path = Path(args.input)
	if not input_path.exists():
		raise FileNotFoundError(f"Input file not found: {input_path.resolve()}")

	df = pd.read_excel(input_path, sheet_name=args.sheet)
	skills_col = find_skills_column(df)
	transactions = parse_transactions(df[skills_col])
	basket = build_basket(transactions)

	if basket.empty:
		rules = pd.DataFrame(
			columns=["antecedent", "consequent", "support", "confidence", "lift", "count"]
		)
		frequent_itemsets = pd.DataFrame(columns=["support", "itemsets"])
	else:
		frequent_itemsets = apriori(
			basket,
			min_support=args.min_support,
			use_colnames=True,
			max_len=args.max_len,
		)

		if frequent_itemsets.empty:
			rules = pd.DataFrame(
				columns=["antecedent", "consequent", "support", "confidence", "lift", "count"]
			)
		else:
			raw_rules = association_rules(
				frequent_itemsets,
				metric=args.metric,
				min_threshold=args.min_confidence,
			)
			rules = normalize_rules(raw_rules, len(transactions))

	item_support = build_item_support(basket)

	rules.to_csv(args.out_rules, index=False)
	item_support.to_csv(args.out_items, index=False)

	itemsets_out = frequent_itemsets.copy()
	itemsets_out["itemsets"] = itemsets_out["itemsets"].apply(lambda s: ", ".join(sorted(list(s))))
	itemsets_out.to_csv(args.out_itemsets, index=False)

	print(f"Rows read: {len(df)}")
	print(f"Transactions used: {len(transactions)}")
	print(f"Unique skills: {basket.shape[1]}")
	print(f"Frequent itemsets: {len(frequent_itemsets)}")
	print(f"Rules written: {len(rules)} -> {Path(args.out_rules).resolve()}")
	print(f"Item support written: {len(item_support)} -> {Path(args.out_items).resolve()}")
	print(f"Frequent itemsets written: {len(frequent_itemsets)} -> {Path(args.out_itemsets).resolve()}")


if __name__ == "__main__":
	main()
