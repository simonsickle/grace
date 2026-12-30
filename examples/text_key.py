import grace


@grace.compile
def text_key(value: str) -> str:
    """Trim the key and lowercase it."""


key = text_key.bind(
    db=":memory:",
    policy=grace.Policy(operations=("trim", "lower", "trim|lower")),
)
for pair in [(" Yellow ", "yellow"), (" Blue", "blue"), ("RED  ", "red")]:
    key.observe(*pair)
for pair in [(" SAVE ", "save"), (" Next ", "next")]:
    key.verify(*pair)

print(key("  ÉCLAIR  "))  # éclair
print(key.inspect()["formats"][0]["programs"][0]["expression"])  # lower(trim(input))
key.close()
