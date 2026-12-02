import { el, clear, loadingState, errorState, emptyState, spinnerLabel, labeledField, notify, confirmAction, navigate, encodeKey, slugifyKey, plural, validateKey, validateRequired, reportFieldErrors, messageOf, createFolderBrowser, type FieldControl, type MountOptions, type Route } from '../ui.js';
import { api } from '../core/api.js';
import type { DeleteResponse, RepositoryConfig, RepositoryFiles, RepositoryList } from '../core/api.js';
import { Row, Stack, Grid, Page, Heading, Card, InlineHint, LineHint, FieldGroup, Badge, Notice, Button, LinkButton, Input, Select, Option, List, CollectionRow, Form, IconButton } from '../components.js';

export function mount(route: Route, _options: MountOptions = {}) {
  const root = Page({});

  root.appendChild(el('header', {}, Heading(1, 'Repositories')));

  // Add repository form
  const addToggle = Button('+ New repository', { variant: 'primary', small: true });
  const nameInput = Input({ name: 'display_name', required: true, autocomplete: 'off' });
  const pathInput = Input({ name: 'path', required: true, autocomplete: 'off', placeholder: '/home/you/code/project' });
  const keyInput = Input({ name: 'internal_name', required: true, autocomplete: 'off', placeholder: 'project' });
  const typeSelect = Select({ name: 'type' },
    Option('', 'Auto detect'),
    Option('plain', 'Plain folder'),
    Option('git', 'Git repository'),
  );
  const browseButton = Button('Browse');
  const browser = createFolderBrowser(selectFolder);
  const browsePanel = browser.element;
  const formError = Notice({ level: 'error' });
  const addSave = Button('Add repository', { variant: 'primary', submit: true });
  const addCancel = Button('Cancel');
  const nameField = labeledField('Name', nameInput);
  const pathField = labeledField('Path', pathInput);
  const keyField = labeledField('Key', keyInput, { hint: 'Letters, numbers, hyphens and underscores only.' });
  const typeField = labeledField('Type', typeSelect);
  const addForm = Form({ novalidate: true, hidden: true, class: 'inset' },
    el('header', {}, Heading(3, 'New repository')),
    Grid({ columns: 2 }, nameField.wrapper, keyField.wrapper),
    FieldGroup(pathField.wrapper, Row(browseButton)),
    typeField.wrapper,
    browsePanel,
    formError,
    Row(addSave, addCancel),
  );

  const repoList = el('div', {});
  const listHeader = el('header', {}, Row(Heading(2, 'Repositories'), addToggle));
  const listCard = Card(listHeader, addForm, repoList);
  root.appendChild(listCard);

  interface ScreenState {
    repositories: RepositoryConfig[];
    selectedKey: string | null;
    detailToken: number;
    actionsBusy: boolean;
  }

  const state: ScreenState = {
    repositories: [],
    selectedKey: route.key || null,
    detailToken: 0,
    actionsBusy: false,
  };
  let destroyed = false;

  function openAddForm() {
    addForm.hidden = false;
  }

  function closeAddForm() {
    addForm.hidden = true;
    browser.hide();
  }

  function resetAddForm() {
    nameInput.value = '';
    pathInput.value = '';
    keyInput.value = '';
    typeSelect.value = '';
    nameField.setError('');
    pathField.setError('');
    keyField.setError('');
    formError.textContent = '';
    browser.hide();
  }

  addToggle.addEventListener('click', () => {
    openAddForm();
    nameInput.focus();
  });
  addCancel.addEventListener('click', () => {
    closeAddForm();
    resetAddForm();
  });

  // Browse
  function selectFolder(path: string): void {
    pathInput.value = path;
    const folderName = path.replace(/\/+$/, '').split('/').pop() || 'repository';
    if (!nameInput.value.trim()) nameInput.value = folderName;
    if (!keyInput.value.trim()) keyInput.value = slugifyKey(folderName);
    pathInput.focus();
  }

  browseButton.addEventListener('click', () => {
    browser.open(pathInput.value.trim() || '~');
  });

  addForm.addEventListener('submit', async (event) => {
    event.preventDefault();
    if (state.actionsBusy) return;
    nameField.setError('');
    pathField.setError('');
    keyField.setError('');
    formError.textContent = '';
    const displayName = nameInput.value.trim();
    const path = pathInput.value.trim();
    const internalName = keyInput.value.trim();
    const errors: FieldControl[] = [];
    validateRequired(nameField, displayName, 'Name is required.', errors);
    validateRequired(pathField, path, 'Path is required.', errors);
    validateKey(keyField, internalName, errors);
    if (reportFieldErrors(errors)) return;
    const payload: { display_name: string; internal_name: string; path: string; type?: string } = {
      display_name: displayName,
      internal_name: internalName,
      path,
    };
    if (typeSelect.value) payload.type = typeSelect.value;
    state.actionsBusy = true;
    addSave.disabled = true;
    addSave.replaceChildren(spinnerLabel('Adding…'));
    try {
      const saved = await api.post<RepositoryConfig>('/api/repositories', payload);
      notify('Repository added.', { level: 'success' });
      resetAddForm();
      closeAddForm();
      navigate(`#/repositories/${encodeKey(saved.internal_name)}`);
    } catch (error) {
      formError.textContent = messageOf(error) || 'Could not add the repository.';
      notify(messageOf(error) || 'Could not add the repository.', { level: 'error' });
    } finally {
      if (!destroyed) {
        state.actionsBusy = false;
        addSave.disabled = false;
        addSave.textContent = 'Add repository';
      }
    }
  });

  function repositoryRow(repo: RepositoryConfig): HTMLLIElement {
    const selected = repo.internal_name === state.selectedKey;
    const open = () => navigate(selected
      ? '#/repositories'
      : `#/repositories/${encodeKey(repo.internal_name)}`);
    const deleteButton = IconButton('×', { title: 'Delete repository' });
    deleteButton.addEventListener('click', () => deleteRepository(repo));
    return CollectionRow({
      title: repo.display_name || repo.internal_name,
      meta: Badge(repo.repo_type),
      path: repo.path,
      onClick: open,
      action: deleteButton,
      selected,
    });
  }

  function renderRepoList(mode: 'ready' | 'loading' | 'error' = 'ready', message = ''): void {
    clear(repoList);
    if (mode === 'loading') {
      repoList.appendChild(loadingState('Loading repositories…'));
      return;
    }
    if (mode === 'error') {
      repoList.appendChild(errorState(message || 'Could not load repositories.', loadRepositories));
      return;
    }
    if (state.repositories.length === 0) {
      repoList.appendChild(emptyState(
        'No repositories',
        'Add a folder to make its files available to your conversations.',
      ));
      return;
    }
    const list = List();
    for (const repo of state.repositories) {
      list.appendChild(repositoryRow(repo));
      if (repo.internal_name === state.selectedKey) {
        const detail = el('li', { class: 'list-detail' });
        const panel = el('div', { class: 'inset stack' });
        detail.appendChild(panel);
        list.appendChild(detail);
        renderDetails(repo, panel);
      }
    }
    repoList.appendChild(list);
    if (state.selectedKey && !state.repositories.some((repo) => repo.internal_name === state.selectedKey)) {
      repoList.appendChild(emptyState(
        'Repository not found',
        `There is no repository with the key “${state.selectedKey}”.`,
        LinkButton('Back to repositories', '#/repositories', { small: true }),
      ));
    }
  }

  async function deleteRepository(repo: RepositoryConfig): Promise<void> {
    const confirmed = await confirmAction({
      title: 'Delete repository?',
      message: `“${repo.display_name || repo.internal_name}” will be removed from myAI and detached from every workspace. Files on disk are not touched.`,
      confirmLabel: 'Delete repository',
    });
    if (!confirmed) return;
    try {
      await api.del<DeleteResponse>(`/api/repositories/${encodeKey(repo.internal_name)}`);
      notify('Repository removed and detached from workspaces. Files on disk remain untouched.', { level: 'success' });
      if (state.selectedKey === repo.internal_name) {
        navigate('#/repositories');
      } else {
        await loadRepositories();
      }
    } catch (error) {
      notify(messageOf(error) || 'Could not delete the repository.', { level: 'error' });
    }
  }

  async function loadRepositories(): Promise<void> {
    renderRepoList('loading');
    try {
      const data = await api.get<RepositoryList>('/api/repositories');
      if (destroyed) return;
      state.repositories = Array.isArray(data.repositories) ? data.repositories : [];
      renderRepoList();
      if (state.repositories.length === 0) openAddForm();
    } catch (error) {
      if (destroyed) return;
      renderRepoList('error', messageOf(error));
    }
  }

  function renderDetails(repo: RepositoryConfig, container: HTMLElement): void {
    const token = ++state.detailToken;
    clear(container);

    container.appendChild(el('header', {},
      el('div', {},
        Heading(2, repo.display_name || repo.internal_name),
        Row(Badge(repo.internal_name, { accent: true }), Badge(repo.repo_type)),
      ),
      IconButton('×', { title: 'Close repository', onClick: () => navigate('#/repositories') }),
    ));
    container.appendChild(LineHint(el('code', {}, repo.path)));

    const filesSection = Stack();
    const filesHeader = el('header', {}, Heading(3, 'Files'));
    const filesContainer = el('div', {});
    const filterWrap = el('div', { hidden: true });
    const filterInput = Input({ type: 'search', placeholder: 'Filter files…' });
    const filterField = labeledField('Filter files', filterInput);
    filterWrap.appendChild(filterField.wrapper);
    filesSection.appendChild(filesHeader);
    filesSection.appendChild(filterWrap);
    filesSection.appendChild(filesContainer);
    container.appendChild(filesSection);

    let allFiles: string[] = [];
    let fileCount: HTMLSpanElement | null = null;

    function renderFiles(): void {
      const query = filterInput.value.trim().toLowerCase();
      const visible = query
        ? allFiles.filter((file) => file.toLowerCase().includes(query))
        : allFiles;
      clear(filesContainer);
      if (allFiles.length === 0) {
        filesContainer.appendChild(emptyState(
          'No files found',
          'The folder may be empty or may not be readable by the server.',
        ));
        return;
      }
      if (visible.length === 0) {
        filesContainer.appendChild(emptyState('No matching files', 'Change the filter to see more files.'));
        return;
      }
      const list = el('ul', { class: 'file-list' });
      for (const file of visible) list.appendChild(el('li', {}, file));
      filesContainer.appendChild(list);
      if (visible.length < allFiles.length) {
        filesContainer.appendChild(LineHint(`Showing ${visible.length} of ${plural(allFiles.length, 'file')}.`));
      }
    }

    filterInput.addEventListener('input', renderFiles);

    async function loadFiles(): Promise<void> {
      clear(filesContainer);
      filesContainer.appendChild(loadingState('Listing files…'));
      try {
        const data = await api.get<RepositoryFiles>(`/api/repositories/${encodeURIComponent(repo.internal_name)}/files`);
        if (destroyed || token !== state.detailToken) return;
        allFiles = Array.isArray(data.files) ? data.files : [];
        filterWrap.hidden = allFiles.length <= 20;
        fileCount?.remove();
        fileCount = InlineHint(plural(allFiles.length, 'file'));
        filesHeader.appendChild(fileCount);
        renderFiles();
      } catch (error) {
        if (destroyed || token !== state.detailToken) return;
        clear(filesContainer);
        filesContainer.appendChild(errorState(messageOf(error) || 'Could not list files.', loadFiles));
      }
    }

    loadFiles();
  }

  loadRepositories();

  return {
    element: root,
    destroy() {
      destroyed = true;
      state.detailToken += 1;
    },
  };
}
