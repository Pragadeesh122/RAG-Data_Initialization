import argparse
from handlers import handle_initialize, handle_delete, handle_list, handle_word_to_pdf


def main():
    parser = argparse.ArgumentParser(prog="rag", description="RAG Data Initialization CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # rag initialize
    init_parser = subparsers.add_parser("initialize", help="Initialize the vector store with PDFs")
    init_parser.add_argument("--data-source", required=True, help="Path to a PDF file, or a directory when used with --dir")
    init_parser.add_argument("--index", required=True, help="Name of the Pinecone index")
    init_parser.add_argument("--dir", action="store_true", help="Treat --data-source as a directory of PDFs")
    init_parser.set_defaults(func=handle_initialize)

    # rag list
    list_parser = subparsers.add_parser("list", help="List all vectors and their metadata in an index")
    list_parser.add_argument("--index", required=True, help="Name of the Pinecone index")
    list_parser.add_argument("--include-text", action="store_true", help="Include the text content in the output")
    list_parser.set_defaults(func=handle_list)

    # rag delete
    delete_parser = subparsers.add_parser("delete", help="Delete the Pinecone vector store index")
    delete_parser.add_argument("--index", required=True, help="Name of the Pinecone index to delete")
    delete_parser.set_defaults(func=handle_delete)

    # rag utility
    utility_parser = subparsers.add_parser("utility", help="Utility commands")
    utility_subparsers = utility_parser.add_subparsers(dest="utility_command", help="Available utilities")

    # rag utility word-to-pdf
    word_to_pdf_parser = utility_subparsers.add_parser("word-to-pdf", help="Convert Word documents (.doc/.docx) to PDF")
    word_to_pdf_parser.add_argument("-i", "--input", required=True, help="Path to .doc/.docx file or a directory of Word files")
    word_to_pdf_parser.add_argument("-o", "--output", default=None, help="Output directory for the PDF(s). Defaults to same location as input")
    word_to_pdf_parser.set_defaults(func=handle_word_to_pdf)

    args = parser.parse_args()

    if not hasattr(args, "func"):
        parser.print_help()
        return

    args.func(args)


if __name__ == "__main__":
    main()
