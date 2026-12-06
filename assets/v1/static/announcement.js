/* Dismiss only on this page; a refresh shows the project summary again. */
(() => {
    const banner = document.getElementById('project-summary-announcement');
    if (!banner) return;
    banner.hidden = false;
    banner.querySelector('.announcement-close').addEventListener('click', () => {
        banner.hidden = true;
    });
})();
