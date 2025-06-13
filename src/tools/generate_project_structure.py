import os

def generate_structure(start_path):
    for root, dirs, files in os.walk(start_path):
        if 'venv311' in dirs:  # Remove 'venv' from dirs to skip it
            dirs.remove('venv311')
        if '.git' in dirs:  # Remove '.git' from dirs to skip it
            dirs.remove('.git')
        level = root.replace(start_path, '').count(os.sep)
        indent = ' ' * 4 * level
        if os.path.basename(root) == 'dataframes' or os.path.basename(root) == 'graphs':
            continue
        print(f'{indent}{os.path.basename(root)}/')
        sub_indent = ' ' * 4 * (level + 1)
        for f in files:
            print(f'{sub_indent}{f}')



def print_source_code(start_path):
    for root, dirs, files in os.walk(start_path):
        # Skip the 'venv' directory
        if 'venv' in dirs:
            dirs.remove('venv')
        if '.git' in dirs:  # Remove '.git' from dirs to skip it
            dirs.remove('.git')
        if 'tools' in dirs:
            dirs.remove('tools')
        if 'pid_tuning' in dirs:
            dirs.remove('pid_tuning')

        # Print all files and their contents
        for file in files:
            if file.endswith(('.py', '.json')) and not file.endswith('__init__.py') and not file.startswith('Test'):  # Filter for relevant file types
                file_path = os.path.join(root, file)
                print(f"\n{'=' * 50}\nFile: {file_path}\n{'=' * 50}")
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        print(f.read())
                except Exception as e:
                    print(f"Could not read {file_path}: {e}")


if __name__ == '__main__':
    project_path = 'C:/Users/leonf/Uni/Bachelorarbeit/BA_DE_MEER/ba_cellcontrol/'
    #print_source_code(project_path)
    generate_structure(project_path)




