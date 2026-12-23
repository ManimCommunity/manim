window.addEventListener("DOMContentLoaded", function () {
    function load(video) {
        video.preload = "metadata";
        if (video.dataset.src) {
            video.src = video.dataset.src;
            delete video.dataset.src;
        }
    }

    function unload(video) {
        if (video.dataset.src || video === document.pictureInPictureElement) return;
        video.dataset.src = video.getAttribute("src");
        video.removeAttribute("src");
        video.load();
    }

    const observer = new IntersectionObserver(
        (entries) => {
            for (const { target, isIntersecting } of entries) {
                if (isIntersecting) load(target);
                else unload(target);
            }
        },
    );
    for (const video of document.querySelectorAll("video.manim-video")) {
        observer.observe(video);
    }
});
