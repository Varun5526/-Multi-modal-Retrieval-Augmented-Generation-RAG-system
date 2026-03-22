import re


def clean_text(raw_text: str) -> str:
    """
    Cleans extracted text by removing excessive whitespace,
    blank lines, and normalizing content.
    """
    # Replace multiple whitespace with single space
    text = re.sub(r'[ \t]+', ' ', raw_text)

    # Replace 3+ newlines with 2
    text = re.sub(r'\n{3,}', '\n\n', text)

    # Strip leading/trailing whitespace from each line
    lines = [line.strip() for line in text.split('\n')]

    # Remove empty lines that are too short (likely artifacts)
    lines = [line for line in lines if len(line) > 2 or line == '']

    text = '\n'.join(lines).strip()

    return text
