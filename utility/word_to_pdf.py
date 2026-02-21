import argparse
from pathlib import Path
from docx2pdf import convert


def word_to_pdf(input_path: str, output_dir: str = None) -> str:
    """
    Convert a Word document (.docx) to PDF.

    Args:
        input_path: Path to the .docx file.
        output_dir: Directory to save the PDF. Defaults to the same directory as the input file.

    Returns:
        Path to the generated PDF file.
    """
    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(f"File not found: {input_path}")

    if input_path.suffix.lower() not in (".doc", ".docx"):
        raise ValueError(f"Expected a .doc or .docx file, got: {input_path.suffix}")

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / input_path.with_suffix(".pdf").name
    else:
        output_path = input_path.with_suffix(".pdf")

    convert(str(input_path), str(output_path))

    return str(output_path)


def convert_directory(input_dir: str, output_dir: str = None) -> list[str]:
    """
    Convert all Word documents in a directory to PDF.

    Args:
        input_dir: Directory containing .docx files.
        output_dir: Directory to save PDFs. Defaults to the same directory as the input files.

    Returns:
        List of paths to the generated PDF files.
    """
    input_dir = Path(input_dir)

    if not input_dir.is_dir():
        raise NotADirectoryError(f"Not a directory: {input_dir}")

    docx_files = list(input_dir.glob("*.docx")) + list(input_dir.glob("*.doc"))

    if not docx_files:
        raise FileNotFoundError(f"No .doc or .docx files found in: {input_dir}")

    output_paths = []
    for file in docx_files:
        output_path = word_to_pdf(str(file), output_dir)
        output_paths.append(output_path)

    return output_paths

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert Word documents to PDF.")
    parser.add_argument("-i", "--input", required=True, help="Path to .doc/.docx file or a directory of Word files.")
    parser.add_argument("-o", "--output", default=None, help="Output directory for the PDF(s). Defaults to same location as input.")
    args = parser.parse_args()

    input_path = Path(args.input)

    if input_path.is_dir():
        outputs = convert_directory(str(input_path), args.output)
        for path in outputs:
            print(f"Converted: {path}")
    else:
        output = word_to_pdf(str(input_path), args.output)
        print(f"Converted: {output}")