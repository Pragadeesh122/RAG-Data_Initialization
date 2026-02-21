from pathlib import Path


def handle_initialize(args):
    from rag import initialize_vector_store
    initialize_vector_store(data_source=args.data_source, index_name=args.index, is_directory=args.dir)


def handle_list(args):
    from rag import list_vectors
    list_vectors(index_name=args.index, include_text=args.include_text)


def handle_delete(args):
    from rag import delete_vector_store
    delete_vector_store(index_name=args.index)


def handle_word_to_pdf(args):
    from utility.word_to_pdf import word_to_pdf, convert_directory

    input_path = Path(args.input)

    if input_path.is_dir():
        outputs = convert_directory(str(input_path), args.output)
        for path in outputs:
            print(f"Converted: {path}")
    else:
        output = word_to_pdf(str(input_path), args.output)
        print(f"Converted: {output}")
