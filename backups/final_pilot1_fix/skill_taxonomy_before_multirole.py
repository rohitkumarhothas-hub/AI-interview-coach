"""
Technical Skill Taxonomy

Maps technical roles to their relevant skills and categories.
Used for deterministic role-based question selection.
"""

SKILL_ALIASES = {

    # Cloud
    "aws": ["aws", "amazon web services"],
    "ec2": ["ec2", "amazon ec2"],
    "s3": ["s3", "amazon s3"],
    "vpc": ["vpc", "virtual private cloud"],
    "iam": ["iam", "identity and access management"],
    "rds": ["rds", "amazon rds"],
    "lambda": ["aws lambda", "lambda functions"],
    "cloudwatch": ["cloudwatch", "amazon cloudwatch"],
    "azure": ["azure", "microsoft azure"],
    "gcp": ["gcp", "google cloud platform"],
    "gcp_compute_engine": [
        "compute engine",
        "google compute engine",
        "gcp compute engine",
        "google cloud compute engine",
    ],
    "gcp_cloud_storage": [
        "google cloud storage",
        "gcp cloud storage",
        "cloud storage",
        "gcs bucket",
    ],
    "gke": [
        "google kubernetes engine",
        "gke",
    ],
    "gcp_vpc": [
        "google cloud vpc",
        "gcp vpc",
        "vpc network",
        "vpc networking",
    ],
    "gcp_iam": [
        "google cloud iam",
        "gcp iam",
        "cloud iam",
    ],
    "gcp_cloud_operations": [
        "google cloud operations",
        "cloud operations",
        "operations suite",
        "stackdriver",
    ],
    "gcp_cloud_monitoring": [
        "google cloud monitoring",
        "cloud monitoring",
    ],
    "gcp_cloud_logging": [
        "google cloud logging",
        "cloud logging",
    ],
    "gcp_cloud_sql": [
        "google cloud sql",
        "cloud sql",
    ],
    "gcp_cloud_run": [
        "google cloud run",
        "cloud run",
    ],
    "terraform": ["terraform"],
    "cloudformation": ["cloudformation", "aws cloudformation"],

    # Containers and DevOps
    "docker": ["docker", "docker containers"],
    "kubernetes": ["kubernetes", "k8s"],
    "helm": ["helm"],
    "jenkins": ["jenkins"],
    "github_actions": ["github actions"],
    "gitlab_ci": ["gitlab ci", "gitlab pipelines"],
    "cicd": ["ci/cd", "continuous integration", "continuous delivery"],
    "linux": ["linux"],
    "bash": ["bash", "shell scripting"],
    "ansible": ["ansible"],
    "prometheus": ["prometheus"],
    "grafana": ["grafana"],

    # Python
    "python": ["python"],
    "fastapi": ["fastapi"],
    "django": ["django"],
    "flask": ["flask"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "pytest": ["pytest"],

    # Frontend
    "javascript": ["javascript", "js"],
    "typescript": ["typescript", "ts"],
    "react": ["react", "react.js", "reactjs"],
    "nextjs": ["next.js", "nextjs"],
    "html": ["html"],
    "css": ["css"],
    "tailwind": ["tailwind", "tailwind css"],
    "redux": ["redux"],

    # Backend
    "nodejs": ["node.js", "nodejs"],
    "express": ["express", "express.js"],
    "java": ["java"],
    "spring_boot": ["spring boot", "springboot"],
    "hibernate": ["hibernate"],
    "dotnet": [".net", "dotnet", "asp.net"],
    "csharp": ["c#", "c sharp"],

    # Databases
    "sql": ["sql", "structured query language"],
    "mysql": ["mysql"],
    "postgresql": ["postgresql", "postgres"],
    "mongodb": ["mongodb", "mongo db"],
    "sqlite": ["sqlite"],
    "redis": ["redis"],
    "oracle": ["oracle database"],

    # AI and Data Science
    "machine_learning": ["machine learning", "ml"],
    "deep_learning": ["deep learning"],
    "tensorflow": ["tensorflow"],
    "pytorch": ["pytorch"],
    "scikit_learn": ["scikit-learn", "sklearn"],
    "llm": ["llm", "large language model", "large language models"],
    "rag": ["rag", "retrieval augmented generation"],
    "langchain": ["langchain"],
    "langgraph": ["langgraph"],
    "embeddings": ["embeddings", "vector embeddings"],
    "prompt_engineering": ["prompt engineering"],

    # General engineering
    "rest_api": ["rest api", "rest apis", "restful api"],
    "microservices": ["microservices", "microservice architecture"],
    "git": ["git"],
    "github": ["github"],
    "data_structures": ["data structures"],
    "algorithms": ["algorithms"],
    "oops": ["oops", "object oriented programming"],
    "networking": ["networking", "computer networks"],
    "security": ["security", "cybersecurity"],
}


ROLE_TAXONOMY = {

    "cloud_engineering": {
        "aliases": [
            "cloud engineer",
            "cloud engineering",
            "cloud administrator",
            "cloud infrastructure engineer",
            "site reliability engineer",
            "sre",
            "devops engineer",
        ],

        "core_skills": [
            "gcp",
            "gcp_compute_engine",
            "gcp_cloud_storage",
            "gcp_vpc",
            "gcp_iam",
            "gcp_cloud_sql",
            "aws",
            "azure",
            "ec2",
            "s3",
            "vpc",
            "iam",
            "linux",
            "networking",
        ],

        "advanced_skills": [
            "terraform",
            "cloudformation",
            "gke",
            "gcp_cloud_operations",
            "gcp_cloud_monitoring",
            "gcp_cloud_logging",
            "gcp_cloud_run",
            "kubernetes",
            "docker",
            "cicd",
            "prometheus",
            "grafana",
            "security",
            "microservices",
        ],
    },

    "python_full_stack": {
        "aliases": [
            "python full stack developer",
            "python fullstack developer",
            "full stack python developer",
            "fullstack python developer",
        ],

        "core_skills": [
            "python",
            "fastapi",
            "django",
            "flask",
            "javascript",
            "react",
            "html",
            "css",
            "sql",
        ],

        "advanced_skills": [
            "rest_api",
            "microservices",
            "postgresql",
            "mongodb",
            "redis",
            "security",
            "docker",
        ],
    },

    "frontend_development": {
        "aliases": [
            "frontend developer",
            "front end developer",
            "react developer",
            "react.js developer",
        ],

        "core_skills": [
            "javascript",
            "typescript",
            "react",
            "html",
            "css",
        ],

        "advanced_skills": [
            "nextjs",
            "redux",
            "tailwind",
            "rest_api",
        ],
    },

    "backend_development": {
        "aliases": [
            "backend developer",
            "back end developer",
            "python backend developer",
            "backend engineer",
        ],

        "core_skills": [
            "python",
            "java",
            "fastapi",
            "django",
            "flask",
            "sql",
            "rest_api",
        ],

        "advanced_skills": [
            "microservices",
            "postgresql",
            "mongodb",
            "redis",
            "docker",
            "security",
        ],
    },

    "java_development": {
        "aliases": [
            "java developer",
            "java backend developer",
            "spring boot developer",
        ],

        "core_skills": [
            "java",
            "oops",
            "sql",
            "spring_boot",
            "hibernate",
        ],

        "advanced_skills": [
            "microservices",
            "rest_api",
            "docker",
            "kubernetes",
            "security",
        ],
    },

    "ai_engineering": {
        "aliases": [
            "ai engineer",
            "artificial intelligence engineer",
            "machine learning engineer",
            "ml engineer",
            "generative ai engineer",
        ],

        "core_skills": [
            "python",
            "machine_learning",
            "numpy",
            "pandas",
            "scikit_learn",
        ],

        "advanced_skills": [
            "deep_learning",
            "tensorflow",
            "pytorch",
            "llm",
            "rag",
            "langchain",
            "embeddings",
        ],
    },

    "data_analytics": {
        "aliases": [
            "data analyst",
            "data analytics",
            "business analyst",
        ],

        "core_skills": [
            "sql",
            "python",
            "pandas",
            "numpy",
        ],

        "advanced_skills": [
            "machine_learning",
            "scikit_learn",
        ],
    },
}
